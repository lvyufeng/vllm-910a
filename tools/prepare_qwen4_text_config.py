#!/usr/bin/env python3
"""Create a text-only upstream Qwen4 model directory for vLLM on Ascend 910A.

The HF checkpoint is a multimodal Qwen4MoeForConditionalGeneration with the
text config nested under ``text_config`` and mRoPE enabled.  This release only
supports vLLM's upstream ``qwen4_exp_text`` layout (``Qwen4ExpForCausalLM``)
with the original mRoPE sections, so the separate model directory keeps the
upstream config shape.  ``--upstream`` is accepted for command-line
compatibility; it does not select a different layout.  Only the config is
rewritten; the safetensors files and tokenizer files are symlinked from the
source directory.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

# Keep the MTP fields in the text config: vLLM uses
# ``mtp_num_hidden_layers`` to size speculative decoding.
TEXT_KEYS_DROP: list[str] = []

# Symlink all tokenizer / generation support files.  Safetensors and the index
# are linked separately.
SUPPORT_FILES = [
    "tiktoken.model",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "qwen4_detector.py",
    "tokenizer_config.json",
    "generation_config.json",
    "README-tokenizer.md",
    "configuration.json",
    "processing_qwen4.py",
    "preprocessor_config.json",
    "processor_config.json",
]

UPSTREAM_SUFFIX = "-vllm35"


def text_config(outer: dict, *, upstream: bool = True) -> dict:
    if not upstream:
        raise ValueError("only the upstream Qwen4Exp config is supported")
    text = dict(outer["text_config"])
    for key in TEXT_KEYS_DROP:
        text.pop(key, None)

    rope = dict(text.get("rope_parameters") or {})
    if not rope.get("mrope_section"):
        raise ValueError("Qwen4Exp needs mrope_section from the original checkpoint")
    text["rope_parameters"] = rope

    text["model_type"] = "qwen4_exp_text"
    text["architectures"] = ["Qwen4ExpForCausalLM"]
    text["tie_word_embeddings"] = False
    text["torch_dtype"] = "float16"
    text["dtype"] = "float16"
    if outer.get("transformers_version"):
        text["transformers_version"] = outer["transformers_version"]
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    ap.add_argument("--dst", type=Path)
    ap.add_argument(
        "--upstream",
        action="store_true",
        help="Accepted for compatibility; upstream Qwen4Exp is the only supported layout",
    )
    args = ap.parse_args()
    src = args.src.resolve(strict=True)
    target = args.dst or src.with_name(src.name + UPSTREAM_SUFFIX)
    if target.is_symlink():
        ap.error("--dst must be a separate directory, not a symlink")
    dst = target.resolve()
    if src == dst:
        ap.error("--dst must not point to the source checkpoint")
    text = text_config(json.loads((src / "config.json").read_text()))
    dst.mkdir(parents=True, exist_ok=True)
    config = dst / "config.json"
    if not config.is_symlink() and config.exists():
        existing = json.loads(config.read_text()).get("architectures")
        if existing != text["architectures"]:
            ap.error(f"refusing to replace a different model configuration in {dst}")
    sources = list(src.glob("*.safetensors"))
    sources.extend(
        src / name for name in ["model.safetensors.index.json", *SUPPORT_FILES] if (src / name).is_file()
    )
    for source in sources:
        link = dst / source.name
        if link.exists() and not link.is_symlink():
            ap.error(f"refusing to replace a local file: {link}")
    # Replace the directory entry, never follow a config link into another stack.
    with tempfile.NamedTemporaryFile(mode="w", dir=dst, delete=False) as f:
        json.dump(text, f, indent=2, sort_keys=True)
        os.fchmod(f.fileno(), 0o644)
    os.replace(f.name, config)
    print(f"wrote {config} (arch={text['architectures']})")

    for source in sources:
        link = dst / source.name
        if link.is_symlink():
            if link.readlink() == source:
                continue
            link.unlink()
        os.symlink(source, link)
    print(f"symlinked safetensors and tokenizer files into {dst}")


if __name__ == "__main__":
    main()
