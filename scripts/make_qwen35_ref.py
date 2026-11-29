"""Build a tiny random Qwen3.5/3.8-architecture model with the reference
`transformers` implementation and record what it computes.

Writes <out>/ (config.json + model.safetensors, real tensor names) and
<out>/ref.npz with last-position logits and greedy continuations for a few
prompts, so the MLX port can be checked against the reference without torch
in the test run.

    .venv/bin/python scripts/make_qwen35_ref.py models/qwen35-tiny
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

out = Path(sys.argv[1])
torch.manual_seed(0)
layers = 8
cfg = Qwen3_5Config(
    text_config=dict(
        vocab_size=300, hidden_size=64, intermediate_size=160, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=6, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"]
        if layers == 4 else (["linear_attention"] * 3 + ["full_attention"]) * (layers // 4),
        rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                         "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 0],
                         "mrope_interleaved": True},
        partial_rotary_factor=0.25, eos_token_id=299, bos_token_id=299,
        tie_word_embeddings=False,
    ),
    vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                       out_hidden_size=64, patch_size=16),
)
model = Qwen3_5ForConditionalGeneration(cfg).eval().float()
with torch.no_grad():
    for name, p in model.named_parameters():
        if p.ndim >= 2:
            p.copy_(torch.randn_like(p) / (p.shape[-1] ** 0.5) * (1.0 if "embed" not in name else 8.0))
        else:
            p.add_(0.2 * torch.randn_like(p))  # norms, A_log, dt_bias: move off their init
model.save_pretrained(out, safe_serialization=True)
c = json.loads((out / "config.json").read_text())
c["lsh_tokenizer"] = "bytes"
(out / "config.json").write_text(json.dumps(c, indent=1))
(out / "generation_config.json").unlink(missing_ok=True)

prompts = [list(b"hello world, this is a test"), list(b"layer swap"),
           list(range(1, 150))]  # the long one crosses the reference's 64-token chunking
ref = {}
with torch.no_grad():
    for i, p in enumerate(prompts):
        ids = torch.tensor([p])
        ref[f"prompt{i}"] = np.array(p)
        ref[f"logits{i}"] = model(input_ids=ids).logits[0, -1].numpy()
        gen = model.generate(ids, max_new_tokens=12, do_sample=False, eos_token_id=None, pad_token_id=0)
        ref[f"tokens{i}"] = gen[0, len(p):].numpy()
np.savez(out / "ref.npz", **ref)
print("wrote", out)
for k in list(model.state_dict())[:60]:
    print(k, tuple(model.state_dict()[k].shape))
print(len(model.state_dict()), "tensors")
print([k for k in model.state_dict() if "layers" not in k and "visual" not in k])
