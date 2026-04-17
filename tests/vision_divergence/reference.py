#!/usr/bin/env python3
"""
Dump HuggingFace Qwen3-VL / Qwen2.5-VL vision-encoder intermediates so they
can be compared against hipfire's dumps (written when HIPFIRE_VISION_DUMP is set).

Usage:
    python reference.py --image path.jpg --dtype bf16 --out ref_bf16/
    python reference.py --image path.jpg --dtype f32  --out ref_f32/

File naming must stay in sync with crates/engine/src/qwen35_vl.rs::vision_forward:
    00_patch_embed, 01_pos_embed,
    02_block_00 .. 28_block_26,
    29_merger_norm, 30_merger_fc1_gelu, 31_final_output.
"""
import argparse
import json
import pathlib
import sys

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def save(out_dir: pathlib.Path, name: str, tensor: torch.Tensor, source_dtype: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t = tensor.detach().to(torch.float32).cpu().contiguous()
    (out_dir / f"{name}.bin").write_bytes(t.numpy().tobytes())
    (out_dir / f"{name}.json").write_text(json.dumps({
        "shape": list(t.shape),
        "dtype": "f32",
        "source_dtype": source_dtype,
    }))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct",
                    help="HuggingFace model id (override for Qwen3-VL variants)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=dtype,
    ).to(args.device).eval()

    # Some checkpoints nest the vision tower under model.model.visual.
    visual = getattr(model, "visual", None) or model.model.visual

    captures: dict[str, torch.Tensor] = {}
    hooks = []

    def hook_out(name: str):
        def h(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captures[name] = t
        return h

    def hook_in(name: str):
        def h(_mod, inp):
            captures[name] = inp[0]
        return h

    # After patch embedding; before pos embedding.
    hooks.append(visual.patch_embed.register_forward_hook(hook_out("00_patch_embed")))
    # Input to block 0 is (patch_embed + pos_embed), so capture it there.
    hooks.append(visual.blocks[0].register_forward_pre_hook(hook_in("01_pos_embed")))
    for i, blk in enumerate(visual.blocks):
        hooks.append(blk.register_forward_hook(hook_out(f"{2 + i:02d}_block_{i:02d}")))

    # Merger: layernorm + MLP(fc1, gelu, fc2). Works for Qwen2.5-VL merger layout.
    hooks.append(visual.merger.ln_q.register_forward_hook(hook_out("29_merger_norm")))
    # mlp is typically Sequential(Linear, GELU, Linear) — capture after GELU.
    hooks.append(visual.merger.mlp[1].register_forward_hook(hook_out("30_merger_fc1_gelu")))
    hooks.append(visual.merger.register_forward_hook(hook_out("31_final_output")))

    image = Image.open(args.image).convert("RGB")
    inputs = processor(images=image, text="describe", return_tensors="pt").to(args.device)

    with torch.no_grad():
        pixel_values = inputs["pixel_values"].to(dtype)
        grid_thw = inputs["image_grid_thw"]
        visual(pixel_values, grid_thw=grid_thw)

    for h in hooks:
        h.remove()

    out_dir = pathlib.Path(args.out)
    for name, tensor in captures.items():
        save(out_dir, name, tensor, args.dtype)

    print(f"wrote {len(captures)} dumps to {out_dir} (dtype={args.dtype})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
