"""lsh — run LLMs whose weights do not fit in memory, one layer at a time."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from .index import Config, ModelIndex

MB = 2**20
BENCH_PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Explain how a transformer language model produces its next token.",
    "Write a short poem about memory.",
    "List three uses for a paperclip.",
]


def _engine_args(p):
    p.add_argument("--model", required=True, help="directory with config.json + *.safetensors")
    p.add_argument("--budget-mb", type=float, help="max resident weight bytes (default: unlimited)")
    p.add_argument("--kv-budget-mb", type=float, help="KV cache spills to disk beyond this")
    p.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--no-page-cache", action="store_true",
                   help="bypass the OS file cache so every swap is a real disk read")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)


def _engine(a):
    from .engine import Engine
    return Engine(a.model, a.budget_mb, a.kv_budget_mb, a.dtype,
                  prefetch=not a.no_prefetch, no_page_cache=a.no_page_cache)


def _report(s, t):
    b = "unlimited" if s["budget_mb"] is None else f"{s['budget_mb']:.0f} MB"
    dec = t["decode_tok_per_s"]
    lines = [
        f"budget {b} | weights {s['model_weights_mb']:.0f} MB ({s['dtype']}) | "
        f"largest group {s['largest_group_mb']:.0f} MB | head streamed: {s['stream_head']}"
        + (f" | packed in memory, {s['work_mb']:.0f} MB reserved for the running layer"
           if s.get("packed") else ""),
        f"tokens       {t['prompt_tokens']} prompt, {t['new_tokens']} new in {t['total_s']:.2f}s "
        f"(first token {t['first_token_s']:.2f}s)",
        f"speed        {dec:.2f} tok/s decode" if dec else "speed        n/a (1 step)",
        f"peak memory  weights resident {s['store_high_water_mb']:.0f} MB | "
        f"MLX {s['mlx_peak_mb']:.0f} MB | process RSS {s['max_rss_mb']:.0f} MB",
        f"swapping     {s['layer_loads']} loads, {s['cache_hits']} hits, {s['evictions']} evictions, "
        f"{s['disk_read_mb']:.0f} MB read",
        f"layer load   read {s['load_read_s_mean'] * 1e3:.1f} ms mean / {s['load_read_s_max'] * 1e3:.1f} ms max; "
        f"blocked {s['load_wait_s_mean'] * 1e3:.1f} ms mean "
        f"({s['prefetched_loads']} prefetched, {s['prefetch_skipped']} skipped)",
        "time         " + ", ".join(f"{k} {v:.2f}s" for k, v in s["time_s"].items())
        + f", blocked on loads {s['load_wait_s_total']:.2f}s",
        f"kv cache     spilled: {t['kv']['spilled']} ({t['kv']['disk_mb']:.1f} MB on disk, "
        f"{t['kv']['peak_resident_mb']:.1f} MB peak resident)",
    ]
    return "\n".join(lines)


def cmd_generate(a):
    from .tok import chatml, load_tokenizer
    eng = _engine(a)
    tok = load_tokenizer(a.model, eng.cfg)
    texts = [chatml(p, a.think) if a.chatml or a.think else p for p in a.prompt]
    shown = [0]

    def stream(outs):
        if len(outs) == 1:
            text = tok.decode(outs[0])
            if not text.endswith("�"):
                sys.stdout.write(text[shown[0]:])
                sys.stdout.flush()
                shown[0] = len(text)

    outs, timing = eng.generate([tok.encode(t) for t in texts], a.max_new_tokens,
                                a.temperature, a.seed, on_tokens=stream)
    if len(outs) == 1:
        print()
    else:
        for p, o in zip(a.prompt, outs):
            print(f"--- {p}\n{tok.decode(o)}")
    print("\n" + _report(eng.stats(), timing), file=sys.stderr)
    eng.close()


def cmd_bench(a):
    from .tok import load_tokenizer
    eng = _engine(a)
    tok = load_tokenizer(a.model, eng.cfg)
    prompts = [BENCH_PROMPTS[i % len(BENCH_PROMPTS)] for i in range(a.batch)]
    saved, eng.cfg = eng.cfg, eng.cfg.__class__(**{**eng.cfg.__dict__, "eos_ids": ()})  # fixed length
    outs, timing = eng.generate([tok.encode(p) for p in prompts], a.max_new_tokens, a.temperature, a.seed)
    eng.cfg = saved
    s = eng.stats()
    eng.close()
    if a.json:
        print(json.dumps({"stats": s, "timing": timing, "tokens": outs}))
    else:
        print(_report(s, timing))
    return s, timing, outs


def cmd_compare(a):
    """Run unconstrained and constrained in separate processes (clean peak
    memory for each) and check the generated tokens are identical."""
    base = [sys.executable, "-m", "lsh", "bench", "--json", "--model", a.model,
            "--dtype", a.dtype, "--max-new-tokens", str(a.max_new_tokens),
            "--batch", str(a.batch), "--temperature", str(a.temperature), "--seed", str(a.seed)]
    extra = ["--budget-mb", str(a.budget_mb)]
    if a.kv_budget_mb is not None:
        extra += ["--kv-budget-mb", str(a.kv_budget_mb)]
    if a.no_prefetch:
        extra += ["--no-prefetch"]
    if a.no_page_cache:
        extra += ["--no-page-cache"]
    runs = {}
    for label, args in (("unconstrained", []), ("constrained", extra)):
        r = subprocess.run(base + args, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"{label} run failed:\n{r.stderr}")
        runs[label] = json.loads(r.stdout)
        print(f"== {label}\n{_report(runs[label]['stats'], runs[label]['timing'])}\n")
    same = runs["unconstrained"]["tokens"] == runs["constrained"]["tokens"]
    print("OUTPUT MATCH: " + ("identical tokens" if same else "MISMATCH"))
    if a.json:
        print(json.dumps(runs))
    sys.exit(0 if same else 1)


def cmd_inspect(a):
    import numpy as np
    idx, cfg = ModelIndex(a.model), Config.load(a.model)
    layer = [idx.group_nbytes(i, np.dtype(a.dtype)) for i in range(idx.n_layers)]
    head = idx.group_nbytes("head", np.dtype(a.dtype))
    disk = sum(f.stat().st_size for f in idx.files)
    print(f"{a.model}: {idx.n_layers} layers, hidden {cfg.hidden}, vocab {cfg.vocab}, "
          f"{len(idx.files)} shard(s), {disk / MB:.0f} MB on disk")
    print(f"as {a.dtype}: layers {sum(layer) / MB:.0f} MB ({max(layer) / MB:.1f} MB each), "
          f"lm_head {head / MB:.0f} MB{' (tied to embedding)' if idx.tied else ''}")
    print(f"minimum --budget-mb: {max(layer) / MB:.1f} (one layer; lm_head is streamed when it does not fit)")
    print(f"everything resident:  {(sum(layer) + head) / MB:.0f}")


def cmd_synth(a):
    from .synth import make_synthetic
    out = make_synthetic(a.out, a.layers, a.hidden, a.heads, a.kv_heads, a.inter, a.vocab,
                         a.store_dtype, a.seed, a.tied)
    print(f"wrote {out}")


def cmd_convert(a):
    from .synth import convert
    print(f"wrote {convert(a.model, a.out, a.bits, log=lambda m: print(m, flush=True))}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lsh", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("generate", help="generate text")
    _engine_args(p)
    p.add_argument("--prompt", action="append", required=True, help="repeat to batch prompts")
    p.add_argument("--chatml", action="store_true", help="wrap prompts in ChatML (Qwen)")
    p.add_argument("--think", choices=["on", "off"],
                   help="Qwen3.x: ChatML plus an opened (on) or pre-closed (off) <think> block")
    p.set_defaults(fn=cmd_generate)

    for name, fn in (("bench", cmd_bench), ("compare", cmd_compare)):
        p = sub.add_parser(name, help="benchmark" if name == "bench" else
                           "bench unconstrained vs constrained and verify identical output")
        _engine_args(p)
        p.add_argument("--batch", type=int, default=1)
        p.add_argument("--json", action="store_true")
        p.set_defaults(fn=fn)

    p = sub.add_parser("inspect", help="show per-layer sizes and the minimum budget")
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("make-synthetic", help="write a random Llama-style test model")
    p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--kv-heads", type=int, default=4)
    p.add_argument("--inter", type=int)
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--store-dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tied", action="store_true")
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("convert", help="quantize a checkpoint to cut swap I/O")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bits", type=int, choices=[4, 8], required=True)
    p.set_defaults(fn=cmd_convert)

    a = ap.parse_args(argv)
    if a.cmd == "compare" and a.budget_mb is None:
        ap.error("compare needs --budget-mb")
    a.fn(a)


if __name__ == "__main__":
    main()
