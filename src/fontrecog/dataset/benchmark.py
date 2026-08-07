"""Phase 3 pilot gate: contact sheet + single-process throughput.

Runs the full synthesis pipeline (no torch needed), writes a contact sheet
PNG for visual QA and reports imgs/sec plus label distribution stats.

    .venv/bin/python -m fontrecog.dataset.benchmark --n 200 --sheet 64
"""

from __future__ import annotations

import argparse
import random
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from fontrecog.dataset.synthesis import build_sampler

OUT_DIR = Path("data/pilot")


def contact_sheet(samples: list, cols: int = 8, cell: int = 224) -> Image.Image:
    rows = (len(samples) + cols - 1) // cols
    cap_h = 18
    sheet = Image.new("RGB", (cols * cell, rows * (cell + cap_h)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (img, labels) in enumerate(samples):
        r, c = divmod(i, cols)
        y = r * (cell + cap_h)
        sheet.paste(Image.fromarray(img), (c * cell, y))
        cap = f"{labels['family'][:24]} | {labels['script'][:4]} w{labels['weight']:.2f}"
        draw.text((c * cell + 3, y + cell + 2), cap, fill=(230, 230, 230))
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="samples to benchmark")
    ap.add_argument("--sheet", type=int, default=64, help="samples on the contact sheet")
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    sampler = build_sampler(split=args.split)
    rng = random.Random(args.seed)
    print(f"sampler ready: {len(sampler.families)} families, "
          f"{len(sampler.df)} files, split={args.split}")

    # warmup (font/pool caches)
    for _ in range(10):
        sampler.make_sample(rng)

    samples = []
    fam_counts: Counter[str] = Counter()
    script_counts: Counter[str] = Counter()
    t0 = time.perf_counter()
    for i in range(args.n):
        img, labels = sampler.make_sample(rng)
        fam_counts[labels["family"]] += 1
        script_counts[labels["script"]] += 1
        if len(samples) < args.sheet:
            samples.append((img, labels))
    dt = time.perf_counter() - t0

    print(f"\n{args.n} samples in {dt:.1f}s -> {args.n / dt:.1f} imgs/sec (single proc)")
    print(f"distinct families hit: {len(fam_counts)}")
    print("script mix:", dict(script_counts.most_common()))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sheet_path = OUT_DIR / f"contact_{args.split}.png"
    contact_sheet(samples).save(sheet_path)
    print(f"contact sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
