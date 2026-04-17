# Vision-encoder divergence harness (issue #23)

Measures per-checkpoint numerical drift between hipfire's Qwen3.5-VL vision
forward and a HuggingFace reference, so any "color accuracy" fix can be
validated quantitatively instead of by eyeballing captions.

## What it captures

At 32 checkpoints inside the vision tower (same names on both sides):

- `00_patch_embed` — output of the patch-embedding conv
- `01_pos_embed`  — post–position-embedding add (= input to block 0)
- `02_block_00` .. `28_block_26` — output of each of 27 transformer blocks
- `29_merger_norm` — output of merger LayerNorm
- `30_merger_fc1_gelu` — after merger fc1 + GELU
- `31_final_output` — final vision tokens fed to the LLM

Each checkpoint is written as a raw little-endian `float32` `.bin` plus a
sibling `.json` with `{"shape": [...], "dtype": "f32", "source_dtype": "..."}`.

## Requirements

```
pip install torch transformers pillow accelerate numpy
```

Python 3.10+ and a GPU with enough VRAM to hold the HF Qwen3-VL / Qwen2.5-VL
checkpoint (~16 GB for BF16 7B; reduce to a smaller variant if needed).

## Usage

```bash
# 1. Dump HF reference in BF16 (matches what HF actually does):
python tests/vision_divergence/reference.py \
    --image /path/to/image.jpg \
    --dtype bf16 \
    --out tests/vision_divergence/ref_bf16

# 2. Dump HF reference in F32 (target for the proposed fix):
python tests/vision_divergence/reference.py \
    --image /path/to/image.jpg \
    --dtype f32 \
    --out tests/vision_divergence/ref_f32

# 3. Dump hipfire's intermediates on the same image:
HIPFIRE_VISION_DUMP=tests/vision_divergence/actual \
    cargo run --release -- <your usual vision inference command and flags>

# 4. Compare. Each row shows max|Δ|, mean|Δ|, and relative L2 vs ref.
python tests/vision_divergence/compare.py \
    tests/vision_divergence/ref_bf16 \
    tests/vision_divergence/actual
```

`HIPFIRE_VISION_DUMP` unset → zero overhead, zero semantic change. The engine
behaves exactly as before.

## Interpretation

Issue #23 claims:
1. Preprocessing (patch_embed input) matches HF byte-for-byte.
2. Divergence starts at block 0.
3. By the final layers, relative error is 10–30 %.

After running, expect something like:

```
00_patch_embed               ...   ...        ...        ~0
01_pos_embed                 ...   ...        ...        ~0
02_block_00                  ...   ...        ...       rising
...
28_block_26                  ...   ...        ...       ~0.1–0.3 *
29_merger_norm               ...   ...        ...       similar
...
```

If blocks 00..05 already show `rel_l2` > 0.05 against `ref_bf16`, the
issue's theory is confirmed. After the F32-forward fix (step 3 of the
plan), running against `ref_bf16` and `ref_f32` should both yield
`rel_l2` < 0.01 at every checkpoint.

## Notes on the reference script

`reference.py` targets `AutoModelForImageTextToText` with Qwen2.5-VL-like
structure (`model.visual.patch_embed`, `.blocks[i]`, `.merger.ln_q`,
`.merger.mlp`). If a newer Qwen3-VL checkpoint renames these, adjust the
hook points — the script fails fast and loudly if a module path is
missing.

The hipfire side relies on `model.visual.pos_embed` being added once to
patch-embed output (see `crates/engine/src/qwen35_vl.rs:232`). HF's
equivalent is captured via a forward-pre-hook on `blocks[0]`; if a model
variant injects a different op between pos-embed and the first block,
`01_pos_embed` will diverge on shape/value and needs re-hooking.
