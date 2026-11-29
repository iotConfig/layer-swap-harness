"""Tokenizers: HF tokenizer.json for real models, raw bytes for synthetic ones."""
from __future__ import annotations

from pathlib import Path


class ByteTokenizer:
    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(i % 256 for i in ids).decode("utf-8", errors="replace")


class HFTokenizer:
    def __init__(self, path):
        try:
            from tokenizers import Tokenizer
        except ImportError as e:  # pragma: no cover
            raise SystemExit("pip install tokenizers  (needed for real HF models)") from e
        self.t = Tokenizer.from_file(str(path))

    def encode(self, text):
        return self.t.encode(text).ids

    def decode(self, ids):
        return self.t.decode(list(ids))


def load_tokenizer(model_dir, cfg):
    if cfg.tokenizer == "bytes":
        return ByteTokenizer()
    return HFTokenizer(Path(model_dir) / "tokenizer.json")


def chatml(prompt, think=None):
    """ChatML turn. `think` is for Qwen3.x: "off" pre-fills an empty think
    block (answer directly), "on" opens one, None adds nothing (Qwen2)."""
    tail = {"off": "<think>\n\n</think>\n\n", "on": "<think>\n", None: ""}[think]
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{tail}"
