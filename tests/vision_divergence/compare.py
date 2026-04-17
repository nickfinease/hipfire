#!/usr/bin/env python3
"""
Compare two dirs of vision-encoder dumps and report per-checkpoint divergence.

Usage:
    python compare.py ref_bf16/ actual/ [--threshold 0.01]
"""
import argparse
import json
import pathlib
import sys

import numpy as np


def load(dir_: pathlib.Path, stem: str) -> tuple[np.ndarray, list[int]]:
    meta = json.loads((dir_ / f"{stem}.json").read_text())
    shape = meta["shape"]
    data = np.fromfile(dir_ / f"{stem}.bin", dtype=np.float32)
    return data, shape


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("actual")
    ap.add_argument("--threshold", type=float, default=0.01,
                    help="Fail if any checkpoint's rel_l2 exceeds this (default 0.01)")
    args = ap.parse_args()

    ref = pathlib.Path(args.ref)
    act = pathlib.Path(args.actual)

    ref_stems = {p.stem for p in ref.glob("*.bin")}
    act_stems = {p.stem for p in act.glob("*.bin")}
    common = sorted(ref_stems & act_stems)
    missing_ref = act_stems - ref_stems
    missing_act = ref_stems - act_stems
    if missing_ref:
        print(f"warning: present in actual only: {sorted(missing_ref)}", file=sys.stderr)
    if missing_act:
        print(f"warning: present in ref only:    {sorted(missing_act)}", file=sys.stderr)

    print(f"{'checkpoint':<28} {'elements':>10} {'max_abs':>12} {'mean_abs':>12} {'rel_l2':>10}")
    print("-" * 76)

    worst = 0.0
    worst_name = ""
    for stem in common:
        r, rshape = load(ref, stem)
        a, ashape = load(act, stem)
        if r.size != a.size:
            print(f"{stem:<28} SIZE MISMATCH ref={rshape} actual={ashape}")
            continue
        diff = a - r
        max_abs = float(np.max(np.abs(diff)))
        mean_abs = float(np.mean(np.abs(diff)))
        denom = float(np.linalg.norm(r))
        rel_l2 = float(np.linalg.norm(diff) / denom) if denom > 0 else float("nan")
        flag = " *" if rel_l2 > args.threshold else ""
        print(f"{stem:<28} {r.size:>10d} {max_abs:>12.4e} {mean_abs:>12.4e} {rel_l2:>10.4e}{flag}")
        if rel_l2 > worst:
            worst = rel_l2
            worst_name = stem

    print("-" * 76)
    print(f"worst rel_l2: {worst:.4e} at {worst_name} (threshold {args.threshold})")
    return 0 if worst <= args.threshold else 1


if __name__ == "__main__":
    sys.exit(main())
