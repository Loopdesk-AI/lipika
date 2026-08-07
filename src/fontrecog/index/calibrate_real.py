"""Real-image per-family threshold calibration (v2.3, Phase 11).

Synthetic self-crops (index/calibrate.py) sample the same distribution the
prototypes were built from, so their self-sims are optimistic: real
Chrome/CoreText uploads sit measurably lower — the reason index-only
families had to stay on the conservative global bar. This calibrator swaps
the sample source for held-out *real* crops
(eval/build_real_train.py --split val -> data/real_calib) and sets

    thr_family = shrink * percentile(max-sim vs own prototypes, pct)

Families with < --min-crops real samples keep a scaled fallback: their
synthetic bar (or the global bar) times the median real/synthetic ratio
measured across families that have both. Index-only families get real bars
directly — real_calib covers every manifest row, trained or not.

The global ``unknown_threshold`` is recomputed as p05 of all real top-1
sims. ``--eval`` prints unseen-flagging (data/unseen_eval) and R1
keep-rate (data/real_r1) under the new bars before anything is saved;
``--save`` writes the index config.

    .venv/bin/python -m fontrecog.index.calibrate_real \
        --run runs/v23-convnextv2-tiny --eval --save
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fontrecog.index.build import load_model
from fontrecog.index.retrieval import FontIndex, embed_images


def _load_crops(root: Path) -> dict[str, list[Path]]:
    """family -> crop paths from a build_real_train-style labels.csv."""
    by_fam: dict[str, list[Path]] = defaultdict(list)
    with open(root / "labels.csv") as fh:
        for r in csv.DictReader(fh):
            by_fam[r["family"]].append(root / "images" / r["image"])
    return by_fam


def _embed_paths(model, paths: list[Path], device) -> np.ndarray:
    imgs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            for p in paths]
    return embed_images(model, imgs, device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v23-convnextv2-tiny")
    ap.add_argument("--calib", type=Path, default=Path("data/real_calib"))
    ap.add_argument("--pct", type=float, default=1.0)
    ap.add_argument("--shrink", type=float, default=0.95)
    ap.add_argument("--min-crops", type=int, default=6)
    ap.add_argument("--eval", action="store_true",
                    help="score unseen_eval flagging + real_r1 keep-rate")
    ap.add_argument("--grid", action="store_true",
                    help="sweep pct/shrink on cached embeddings")
    ap.add_argument("--save", action="store_true",
                    help="write thresholds into the index config")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or (
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu"))
    run_dir = Path(args.run)
    model, _ = load_model(run_dir, device)
    index = FontIndex.load(run_dir / "index")
    fam_masks = {f: np.array([r["family"] == f for r in index.rows])
                 for f in index.families}

    by_fam = _load_crops(args.calib)
    old_bars = dict(index.config.get("family_thresholds") or {})
    old_global = index.config.get("unknown_threshold")

    # embed once; thresholds are then a pure function of (pct, shrink)
    fam_self_sims: dict[str, np.ndarray] = {}
    top1_sims: list[float] = []
    for fam, paths in sorted(by_fam.items()):
        if fam not in fam_masks:
            continue
        emb = _embed_paths(model, paths, device)
        top1_sims.extend((emb @ index.vectors.T).max(1).tolist())
        if len(paths) >= args.min_crops:
            fam_self_sims[fam] = (emb @ index.vectors[fam_masks[fam]].T).max(1)

    def derive(pct: float, shrink: float):
        real_bars, ratios = {}, []
        for fam, sims in fam_self_sims.items():
            bar = shrink * float(np.percentile(sims, pct))
            real_bars[fam] = round(bar, 4)
            if fam in old_bars and old_bars[fam] > 0:
                ratios.append(bar / old_bars[fam])
        ratio = float(np.median(ratios)) if ratios else 1.0
        thresholds = dict(real_bars)
        for fam in index.families:
            if fam not in thresholds:
                base = old_bars.get(fam) or 0.66
                thresholds[fam] = round(min(base * ratio, 0.995), 4)
        return thresholds, real_bars, ratio

    thresholds, real_bars, ratio = derive(args.pct, args.shrink)
    new_global = round(float(np.percentile(top1_sims, 5)), 4)
    print(f"real bars: {len(real_bars)} families "
          f"(median real/synth ratio {ratio:.3f}); "
          f"scaled fallback: {len(thresholds) - len(real_bars)}; "
          f"global {old_global} -> {new_global}")

    if args.eval or args.grid:
        def embed_set(root: Path, sample: int = 0):
            by = _load_crops(root)
            paths = [p for ps in by.values() for p in ps]
            if sample and len(paths) > sample:
                rng = np.random.default_rng(5)
                paths = [paths[i] for i in
                         rng.choice(len(paths), sample, replace=False)]
            emb = _embed_paths(model, paths, device)
            sims = emb @ index.vectors.T
            top = sims.argmax(1)
            fams = [index.rows[int(t)]["family"] for t in top]
            return sims[np.arange(len(top)), top], fams

        unseen_s, unseen_f = embed_set(Path("data/unseen_eval"))
        r1_s, r1_f = embed_set(Path("data/real_r1"), sample=400)

        def score(thr: dict[str, float]):
            flag = lambda s, f: float(np.mean(
                [si < thr.get(fi, new_global) for si, fi in zip(s, f)]))
            return flag(unseen_s, unseen_f), flag(r1_s, r1_f)

        if args.grid:
            print("  pct shrink | unseen-flag  R1-keep")
            for pct in (1.0, 5.0, 10.0, 20.0, 30.0):
                for shrink in (0.92, 0.95, 0.98, 1.0):
                    t, _, _ = derive(pct, shrink)
                    uf, rf = score(t)
                    print(f"  {pct:4.0f}  {shrink:.2f} | "
                          f"{uf:11.1%} {1 - rf:8.1%}")
        else:
            uf, rf = score(thresholds)
            print(f"unseen flagging {uf:.1%} | R1 keep {1 - rf:.1%}")

    if args.save:
        index.config["family_thresholds"] = thresholds
        index.config["unknown_threshold"] = new_global
        index.config["threshold_params"] = {
            "source": str(args.calib), "pct": args.pct,
            "shrink": args.shrink, "min_crops": args.min_crops,
            "real_families": len(real_bars), "ratio": round(ratio, 4)}
        index.save(run_dir / "index")
        print(f"saved -> {run_dir / 'index'}")


if __name__ == "__main__":
    main()
