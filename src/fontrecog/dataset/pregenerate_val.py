"""Pre-generate the fixed validation set (plan.md hybrid pipeline: val is
pre-rendered so every eval run scores the exact same images).

Per training file we render N crops from the *val* text pools with a fixed
seed and mild augmentation strength, saved as PNGs + a labels.csv.

    .venv/bin/python -m fontrecog.dataset.pregenerate_val --per-file 6
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from fontrecog.dataset.synthesis import build_sampler

OUT_DIR = Path("data/val_shards")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-file", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--force-script", default=None,
                    help="only this script (e.g. latin top-up shards)")
    ap.add_argument("--display-p", type=float, default=None,
                    help="override display-style probability (1.0 = every "
                         "sample styled; v2.1 val_display shard)")
    ap.add_argument("--small-px-p", type=float, default=None,
                    help="override small-px branch probability (1.0 = every "
                         "sample body-text-sized; v2.3 val_smallpx shard)")
    ap.add_argument("--fake-fat-p", type=float, default=None,
                    help="override fake-fat dilation probability (v2.3)")
    ap.add_argument("--condense-p", type=float, default=None,
                    help="override condense/expand probability (v2.3)")
    args = ap.parse_args()

    if args.display_p is not None:
        from fontrecog.dataset import augment
        augment.DISPLAY_STYLE_P = args.display_p
    from fontrecog.dataset import synthesis
    if args.small_px_p is not None:
        synthesis.SMALL_PX_P = args.small_px_p
    if args.fake_fat_p is not None:
        synthesis.FAKE_FAT_P = args.fake_fat_p
    if args.condense_p is not None:
        synthesis.CONDENSE_P = args.condense_p

    sampler = build_sampler(split="val", strength=args.strength)
    sampler.force_script = args.force_script
    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    sampler.labels.save(args.out / "label_map.json")

    rows = []
    counter = 0
    # iterate files deterministically; per-file RNG seeded by (seed, file)
    for _, row in tqdm(sampler.df.iterrows(), total=len(sampler.df),
                       desc="val shards"):
        rng = random.Random(f"{args.seed}:{row['file']}")
        one = sampler.subset_for_row(row)
        for k in range(args.per_file):
            try:
                img, labels = one.make_sample(rng)
            except RuntimeError:
                continue
            name = f"{counter:06d}.png"
            Image.fromarray(img).save(img_dir / name)
            labels["image"] = name
            labels["file"] = row["file"]
            rows.append(labels)
            counter += 1

    fields = ["image", "file", "family", "family_idx", "script", "script_idx",
              "weight", "width", "italic"]
    with open(args.out / "labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{counter} val images -> {args.out}")


if __name__ == "__main__":
    main()
