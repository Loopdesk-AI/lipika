"""Calibrate per-family unknown thresholds for the retrieval index.

The global ``unknown_threshold`` (p05 of in-catalog real sims) under-flags
unseen fonts that land near *tight* families: an unseen lookalike scoring
0.90 against a family whose own crops score p01 ≈ 0.99 sails over a global
0.66 bar. Per-family bars fix this: for every trained family, render M
augmented crops per (file, script) prototype pair — the same distribution
the prototypes were built from — pool max-sims against the family's own
prototypes, and set

    thr_family = shrink * percentile(self_sims, pct)

Query-time rule (predictor.py): flag ``unknown_font`` when the top-1
family's similarity falls below its own bar, falling back to the global
``unknown_threshold`` for families without calibration. Only *trained*
families (label_map.json) are calibrated: index-only additions — via
``add_fonts.py`` or manifest families awaiting retrain — have real-image
sims well below synthetic self-sims, so the conservative global bar is
the right fallback for them.

Measured on v2.1 (pct=1, shrink=0.95): unseen-font flagging 20.7% -> 44.0%
at R1 keep 95.5%; stylized in-catalog flags drop 9.5% -> 6.9%.

    .venv/bin/python -m fontrecog.index.calibrate --run runs/v21-convnextv2-tiny
"""

from __future__ import annotations

import argparse
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from fontrecog.dataset.synthesis import build_sampler
from fontrecog.index.build import load_model, render_prototype_batch
from fontrecog.index.retrieval import FontIndex, embed_images

CALIB_M = 16
CALIB_PCT = 1.0
CALIB_SHRINK = 0.95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v21-convnextv2-tiny")
    ap.add_argument("--m", type=int, default=CALIB_M,
                    help="renders per (file, script) pair")
    ap.add_argument("--pct", type=float, default=CALIB_PCT)
    ap.add_argument("--shrink", type=float, default=CALIB_SHRINK)
    ap.add_argument("--split", default="train")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    # calibration must sample the *inference* distribution, not training
    # augs: v2.3 small-px/fake-fat/condense widen self-sim spread and
    # collapse the p01 bars (measured: median 0.811 -> 0.664).
    import fontrecog.dataset.synthesis as _syn
    _syn.SMALL_PX_P = 0.0
    _syn.FAKE_FAT_P = 0.0
    _syn.CONDENSE_P = 0.0

    device = torch.device(args.device or (
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu"))
    run_dir = Path(args.run)
    model, _ = load_model(run_dir, device)
    index = FontIndex.load(run_dir / "index")
    sampler = build_sampler(split=args.split, strength=args.strength)

    # calibrate trained families only: untrained (index-only / manifest
    # additions awaiting retrain) get real-image sims well below synthetic
    # self-sims — a per-family bar would over-flag their genuine uploads.
    import json
    trained = set(json.loads(
        (run_dir / "label_map.json").read_text())["families"])

    pairs = {(r["file"], r["script"]) for r in index.rows}
    fam_masks = {f: np.array([r["family"] == f for r in index.rows])
                 for f in index.families}
    fam_sims: dict[str, list[float]] = defaultdict(list)
    t0 = time.time()
    n = 0
    for _, row in sampler.df.iterrows():
        if row["family"] not in trained:
            continue
        scripts = [s for s in str(row["verified_scripts"]).split(",")
                   if (row["file"], s) in pairs]
        for script in scripts:
            rng = random.Random(f"calib:{args.seed}:{row['file']}:{script}")
            imgs = render_prototype_batch(sampler, row, script, args.m, rng)
            if not imgs:
                continue
            emb = embed_images(model, imgs, device)
            mask = fam_masks[row["family"]]
            fam_sims[row["family"]].extend(
                (emb @ index.vectors[mask].T).max(1).tolist())
            n += 1
            if n % 100 == 0:
                print(f"  {n} pairs ({n / (time.time() - t0):.1f}/s)",
                      flush=True)

    thresholds = {
        fam: round(args.shrink * float(np.percentile(v, args.pct)), 4)
        for fam, v in sorted(fam_sims.items())}
    uncalibrated = [f for f in index.families if f not in thresholds]
    index.config["family_thresholds"] = thresholds
    index.config["threshold_params"] = {
        "m": args.m, "pct": args.pct, "shrink": args.shrink,
        "seed": args.seed, "n_families": len(thresholds)}
    index.save(run_dir / "index")
    print(f"calibrated {len(thresholds)} families "
          f"({sum(len(v) for v in fam_sims.values())} sims, "
          f"{time.time() - t0:.0f}s) -> {run_dir / 'index'}")
    if uncalibrated:
        print(f"global-fallback families (untrained/index-only): "
              f"{uncalibrated}")


if __name__ == "__main__":
    main()
