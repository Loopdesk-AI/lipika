"""Evaluate the open-set retrieval channel + calibrate unknown threshold.

    .venv/bin/python -m fontrecog.eval.eval_retrieval \
        --run runs/v11-convnextv2-tiny [--unseen-dir data/unseen_eval] \
        [--write-threshold]

Reports:
  * in-catalog retrieval top-1/top-5 on real R1 crops (vs classifier)
  * max-similarity distributions: in-catalog real / real latin OOD /
    unseen fonts (if --unseen-dir has rendered samples, see build layout)
  * threshold = p05 of in-catalog sims; --write-threshold stores it in
    index_meta.json config.unknown_threshold
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fontrecog.index.build import load_model
from fontrecog.index.retrieval import FontIndex, embed_images


def embed_dir(model, device, root: Path, limit: int | None = None
              ) -> tuple[np.ndarray, list[dict]]:
    """EvalSet layout: root/images/*.png + root/labels.csv."""
    with open(root / "labels.csv") as fh:
        rows = list(csv.DictReader(fh))
    if limit:
        rows = rows[:limit]
    imgs = [np.asarray(Image.open(root / "images" / r["image"])
                       .convert("RGB"), dtype=np.uint8) for r in rows]
    return embed_images(model, imgs, device), rows


def family_sims(index: FontIndex, emb: np.ndarray) -> tuple[np.ndarray, list]:
    """Per query: (max similarity over all prototypes, ranked families)."""
    sims = emb @ index.vectors.T                      # (Q, N)
    n_fam = len(index.families)
    fam_best = np.full((emb.shape[0], n_fam), -2.0, dtype=np.float32)
    np.maximum.at(fam_best.T, index._codes, sims.T)
    order = np.argsort(-fam_best, axis=1)
    return fam_best, order


def pct(a: np.ndarray, q: list[float]) -> list[float]:
    return [round(float(np.percentile(a, x)), 4) for x in q]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v11-convnextv2-tiny")
    ap.add_argument("--r1", default="data/real_r1")
    ap.add_argument("--latin", default="data/real_latin")
    ap.add_argument("--unseen-dir", default=None,
                    help="EvalSet-layout dir of fonts NOT in the index")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--write-threshold", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or (
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu"))
    run_dir = Path(args.run)
    model, _ = load_model(run_dir, device)
    index = FontIndex.load(run_dir / "index")
    fam_idx = {f: i for i, f in enumerate(index.families)}
    report: dict = {"run": run_dir.name, "n_prototypes": len(index.rows)}

    # ---- in-catalog: real R1 -------------------------------------------
    emb, rows = embed_dir(model, device, Path(args.r1), args.limit)
    fam_best, order = family_sims(index, emb)
    y = np.array([fam_idx.get(r["family"], -1) for r in rows])
    valid = y >= 0
    top1 = (order[valid, 0] == y[valid]).mean()
    top5 = (order[valid, :5] == y[valid, None]).any(1).mean()
    max_sim_cat = fam_best[np.arange(len(y)), order[:, 0]]
    report["r1_retrieval_top1"] = round(float(top1), 4)
    report["r1_retrieval_top5"] = round(float(top5), 4)
    report["r1_sim_pcts_p01_p05_p50"] = pct(max_sim_cat, [1, 5, 50])
    print(f"real R1 ({valid.sum()}): retrieval top1 {top1:.4f} "
          f"top5 {top5:.4f} | max-sim p01/p05/p50 "
          f"{report['r1_sim_pcts_p01_p05_p50']}")

    # ---- latin OOD ------------------------------------------------------
    if Path(args.latin, "labels.csv").exists():
        emb_l, _ = embed_dir(model, device, Path(args.latin), args.limit)
        fb, od = family_sims(index, emb_l)
        sims_l = fb[np.arange(len(fb)), od[:, 0]]
        report["latin_sim_pcts_p50_p95"] = pct(sims_l, [50, 95])
        print(f"real latin ({len(sims_l)}): max-sim p50/p95 "
              f"{report['latin_sim_pcts_p50_p95']}")

    # ---- unseen fonts (pre-indexing) -------------------------------------
    if args.unseen_dir and Path(args.unseen_dir, "labels.csv").exists():
        emb_u, rows_u = embed_dir(model, device, Path(args.unseen_dir))
        fb, od = family_sims(index, emb_u)
        sims_u = fb[np.arange(len(fb)), od[:, 0]]
        report["unseen_sim_pcts_p05_p50_p95"] = pct(sims_u, [5, 50, 95])
        in_index = [r["family"] in fam_idx for r in rows_u]
        if any(in_index):  # post-add mode: measure recovery accuracy
            yi = np.array([fam_idx.get(r["family"], -1) for r in rows_u])
            v = yi >= 0
            r_top1 = (od[v, 0] == yi[v]).mean()
            report["unseen_post_add_top1"] = round(float(r_top1), 4)
            print(f"unseen POST-ADD ({v.sum()}): retrieval top1 {r_top1:.4f}"
                  f" | sim p05/p50/p95 {report['unseen_sim_pcts_p05_p50_p95']}")
        else:
            print(f"unseen PRE-ADD ({len(sims_u)}): max-sim p05/p50/p95 "
                  f"{report['unseen_sim_pcts_p05_p50_p95']}")
        report["unseen_families"] = sorted({r["family"] for r in rows_u})

    # ---- threshold -------------------------------------------------------
    thr = round(float(np.percentile(max_sim_cat, 5)), 4)
    report["suggested_unknown_threshold_p05"] = thr
    keep = float((max_sim_cat >= thr).mean())
    print(f"threshold p05(in-catalog) = {thr} (keeps {keep:.1%} of R1)")
    if "unseen_sim_pcts_p05_p50_p95" in report and not report.get(
            "unseen_post_add_top1"):
        emb_u_flag = float((sims_u < thr).mean())
        report["unseen_flagged_rate_at_thr"] = round(emb_u_flag, 4)
        print(f"unseen flagged unknown at thr: {emb_u_flag:.1%}")
    if "latin_sim_pcts_p50_p95" in report:
        report["latin_flagged_rate_at_thr"] = round(
            float((sims_l < thr).mean()), 4)

    # ---- per-family bars (index/calibrate.py), if calibrated -------------
    fam_thr = index.config.get("family_thresholds")
    if fam_thr:
        def bars(fb: np.ndarray, od: np.ndarray) -> np.ndarray:
            return np.array([
                fam_thr.get(index.families[c], thr) for c in od[:, 0]],
                dtype=np.float32)

        top1_sims = max_sim_cat
        keep_pf = float((top1_sims >= bars(fam_best, order)).mean())
        report["r1_keep_rate_perfam"] = round(keep_pf, 4)
        line = f"per-family bars: R1 keep {keep_pf:.1%}"
        if "unseen_sim_pcts_p05_p50_p95" in report and not report.get(
                "unseen_post_add_top1"):
            flag_pf = float((sims_u < bars(fb, od)).mean())
            report["unseen_flagged_rate_perfam"] = round(flag_pf, 4)
            line += f" | unseen flagged {flag_pf:.1%}"
        print(line)

    if args.write_threshold:
        index.config["unknown_threshold"] = thr
        index.save(run_dir / "index")
        print(f"wrote unknown_threshold={thr} to index_meta.json")

    out = run_dir / "retrieval_report.json"
    existing = json.loads(out.read_text()) if out.exists() else {}
    existing.update(report)
    out.write_text(json.dumps(existing, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
