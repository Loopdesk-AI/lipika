"""Phase 4 sanity gate: overfit a 10-family pilot.

Train on the live synthesis stream restricted to 10 families spanning
several scripts; eval on the pre-generated val shards filtered to the same
families. Pass bar (plan.md): ~100% train / >95% val family top-1.

    .venv/bin/python -m fontrecog.train.overfit --steps 300
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from fontrecog.dataset.torch_dataset import SynthDataset
from fontrecog.model.net import FontNet, compute_losses, compute_metrics

PILOT_FAMILIES = [
    "Anek Devanagari", "Baloo 2", "Hind", "Kruti Dev 010",   # devanagari (+legacy)
    "Noto Sans Tamil", "Catamaran",                           # tamil
    "Noto Serif Telugu", "Baloo Tammudu 2",                   # telugu
    "Hind Siliguri",                                          # bengali
    "Noto Sans Malayalam",                                    # malayalam
]

VAL_DIR = Path("data/val_shards")


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_val(families: list[str], fam_to_idx: dict[str, int],
             script_to_idx: dict[str, int], limit_per_family: int = 30):
    """Val-shard crops for the pilot families, remapped to pilot indices."""
    xs, ys = [], {"family_idx": [], "script_idx": [], "weight": [], "italic": []}
    counts: dict[str, int] = {}
    with open(VAL_DIR / "labels.csv") as fh:
        for row in csv.DictReader(fh):
            fam = row["family"]
            if fam not in fam_to_idx or counts.get(fam, 0) >= limit_per_family:
                continue
            counts[fam] = counts.get(fam, 0) + 1
            img = np.array(Image.open(VAL_DIR / "images" / row["image"]))
            xs.append(torch.from_numpy(img).permute(2, 0, 1).float() / 255.0)
            ys["family_idx"].append(fam_to_idx[fam])
            ys["script_idx"].append(script_to_idx[row["script"]])
            ys["weight"].append(float(row["weight"]))
            ys["italic"].append(float(row["italic"]))
    x = torch.stack(xs)
    y = {
        "family_idx": torch.tensor(ys["family_idx"], dtype=torch.long),
        "script_idx": torch.tensor(ys["script_idx"], dtype=torch.long),
        "weight": torch.tensor(ys["weight"], dtype=torch.float32),
        "italic": torch.tensor(ys["italic"], dtype=torch.float32),
    }
    return x, y


@torch.no_grad()
def evaluate(model, x_val, y_val, device, batch: int = 64):
    model.eval()
    outs = []
    for i in range(0, len(x_val), batch):
        out = model(x_val[i:i + batch].to(device))
        outs.append({k: v.cpu() for k, v in out.items()})
    merged = {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
    return compute_metrics(merged, y_val)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="convnextv2_tiny")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=50)
    args = ap.parse_args()

    device = pick_device()
    ds = SynthDataset("train", families=PILOT_FAMILIES)
    space = ds.label_space
    print(f"pilot: {len(space.families)} families, device={device}, "
          f"backbone={args.backbone}")

    loader = DataLoader(ds, batch_size=args.batch, num_workers=args.workers,
                        persistent_workers=args.workers > 0, prefetch_factor=4
                        if args.workers else None)
    x_val, y_val = load_val(PILOT_FAMILIES, space.family_to_idx,
                            space.script_to_idx)
    print(f"val slice: {len(x_val)} crops")

    model = FontNet(args.backbone, n_families=len(space.families)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    t0 = time.perf_counter()
    it = iter(loader)
    for step in range(1, args.steps + 1):
        x, y = next(it)
        x = x.to(device)
        y = {k: v.to(device) for k, v in y.items()}
        model.train()
        out = model(x)
        losses = compute_losses(out, y)
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            train_m = compute_metrics(out, y)
            val_m = evaluate(model, x_val, y_val, device)
            dt = time.perf_counter() - t0
            print(f"step {step:4d} | {dt:5.0f}s | loss {losses['total']:.3f} | "
                  f"train fam@1 {train_m['family_top1']:.3f} | "
                  f"VAL fam@1 {val_m['family_top1']:.3f} "
                  f"fam@5 {val_m['family_top5']:.3f} "
                  f"script@1 {val_m['script_top1']:.3f} "
                  f"wMAE {val_m['weight_mae']:.0f} "
                  f"italic {val_m['italic_acc']:.3f}")

    print("done.")


if __name__ == "__main__":
    main()
