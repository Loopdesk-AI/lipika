"""Phase 6 eval report: score a checkpoint on synthetic val + real R1.

    .venv/bin/python -m fontrecog.eval.report --run runs/<name> \
        --sets data/val_shards data/real_r1

Outputs overall + per-script metrics, top family-confusion pairs, and the
synthetic->real gap; saves JSON next to the checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from fontrecog.dataset.labels import LabelSpace
from fontrecog.model.net import FontNet


class EvalSet(Dataset):
    """PNG dir + labels.csv (family names remapped through the run's space)."""

    def __init__(self, root: Path, space: LabelSpace) -> None:
        self.root = root
        self.space = space
        with open(root / "labels.csv") as fh:
            self.rows = [r for r in csv.DictReader(fh)
                         if r["family"] in space.family_to_idx
                         and r["script"] in space.script_to_idx]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        img = np.array(Image.open(self.root / "images" / r["image"]).convert("RGB"))
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return x, self.space.family_to_idx[r["family"]], \
            self.space.script_to_idx[r["script"]], float(r["weight"])


@torch.no_grad()
def score(model, ds: EvalSet, device, batch: int = 128) -> dict:
    loader = DataLoader(ds, batch_size=batch, num_workers=4)
    model.eval()
    fam_true, fam_pred, fam_top5 = [], [], []
    scr_true, scr_pred = [], []
    w_err = []
    for x, fam, scr, w in tqdm(loader, desc="scoring", leave=False):
        out = model(x.to(device))
        p = out["family"].float().cpu()
        fam_true += fam.tolist()
        fam_pred += p.argmax(1).tolist()
        k = min(5, p.shape[1])
        fam_top5 += (p.topk(k, 1).indices == fam[:, None]).any(1).tolist()
        scr_true += scr.tolist()
        scr_pred += out["script"].float().cpu().argmax(1).tolist()
        w_err += (torch.sigmoid(out["weight"].float().cpu()) - w).abs().mul(800).tolist()

    fam_true, fam_pred = np.array(fam_true), np.array(fam_pred)
    scr_true, scr_pred = np.array(scr_true), np.array(scr_pred)
    per_script: dict[str, dict] = {}
    for s_idx, s_name in enumerate(ds.space.scripts):
        m = scr_true == s_idx
        if not m.any():
            continue
        per_script[s_name] = {
            "n": int(m.sum()),
            "family_top1": round(float((fam_pred[m] == fam_true[m]).mean()), 4),
            "family_top5": round(float(np.array(fam_top5)[m].mean()), 4),
        }
    confusions = Counter()
    for t, p in zip(fam_true, fam_pred):
        if t != p:
            confusions[(ds.space.families[t], ds.space.families[p])] += 1
    return {
        "n": len(ds),
        "family_top1": round(float((fam_pred == fam_true).mean()), 4),
        "family_top5": round(float(np.mean(fam_top5)), 4),
        "script_top1": round(float((scr_pred == scr_true).mean()), 4),
        "weight_mae": round(float(np.mean(w_err)), 1),
        "per_script": per_script,
        "top_confusions": [
            {"true": t, "pred": p, "count": c}
            for (t, p), c in confusions.most_common(15)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sets", nargs="+",
                    default=["data/val_shards", "data/val_shards_latin",
                             "data/real_r1", "data/real_latin"])
    args = ap.parse_args()

    run = Path(args.run)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    space = LabelSpace.load(run / "label_map.json")
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = FontNet(ck["backbone"], n_families=ck["n_families"],
                    n_scripts=ck.get("n_scripts", len(space.scripts)),
                    pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device)
    print(f"run={run.name} backbone={ck['backbone']} step={ck['step']} "
          f"device={device}")

    report: dict[str, dict] = {}
    for s in args.sets:
        root = Path(s)
        if not (root / "labels.csv").exists():
            print(f"skip {s} (no labels.csv)")
            continue
        r = score(model, EvalSet(root, space), device)
        report[root.name] = r
        print(f"\n== {root.name} (n={r['n']}) ==")
        print(f"  family top1 {r['family_top1']:.4f}  top5 {r['family_top5']:.4f}  "
              f"script {r['script_top1']:.4f}  wMAE {r['weight_mae']:.0f}")
        worst = sorted(r["per_script"].items(),
                       key=lambda kv: kv[1]["family_top1"])[:4]
        for name, m in worst:
            print(f"  worst script {name}: top1 {m['family_top1']:.3f} (n={m['n']})")

    if {"val_shards", "real_r1"} <= report.keys():
        gap = report["val_shards"]["family_top1"] - report["real_r1"]["family_top1"]
        report["domain_gap_top1"] = round(gap, 4)
        print(f"\nsynthetic->real top1 gap: {gap:+.4f}")

    out = run / "eval_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
