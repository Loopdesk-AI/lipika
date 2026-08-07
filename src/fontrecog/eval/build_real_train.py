"""Phase 8 (v1.1): real-rasterizer TRAINING set via headless Chrome.

Same Chrome/CoreText pipeline as eval/build_real_r1.py but from the *train*
text pools (word-disjoint from R1's val pools), a different seed, and
parallel Chrome workers. Output feeds RealShards mixing in the train loop —
the direct attack on the +15pt synthetic->real gap.

    .venv/bin/python -m fontrecog.eval.build_real_train \
        --per-file 8 --crops 3 --workers 5

Also builds eval variants (val pools, e.g. the latin OOD real set):
    ... build_real_train --split val --script latin --out data/real_latin \
        --per-file 1 --crops 2 --seed 31

Output: data/real_train/images/*.png + labels.csv (val_shards schema).
Includes latin pages (capped share) so the OOD class sees real rendering too.
"""

from __future__ import annotations

import argparse
import csv
import html
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from fontrecog.data.legacy_encodings import convert
from fontrecog.dataset.labels import weight_to_target
from fontrecog.dataset.synthesis import build_sampler, pick_script
from fontrecog.eval.build_real_r1 import (
    PAGE,
    PALETTES,
    ink_crops,
    recompress,
    screenshot,
)
from fontrecog.render.samples import RTL_SCRIPTS

OUT_DIR = Path("data/real_train")


def render_page(task: dict) -> list[dict]:
    """One Chrome page -> crops + label rows. Runs in a worker thread."""
    row, page_id, crops_per_page, sampler = (
        task["row"], task["page_id"], task["crops"], task["sampler"])
    rng = random.Random(f"realtrain:{task['seed']}:{row['file']}:{page_id}")
    scripts = [s for s in str(row["verified_scripts"]).split(",")
               if s in sampler.texts.pools]
    script = pick_script(scripts, rng, task["force_script"])
    if script is None:
        return []
    encoding = str(row["encoding"] or "unicode")
    legacy = encoding != "unicode"

    words = [sampler.texts.sample(script, task["split"], rng)
             for _ in range(rng.randint(3, 6))]
    text = "<br>".join(html.escape(convert(w, encoding)) for w in words)
    fg, bg = rng.choice(PALETTES)
    page = PAGE.format(
        font_path=Path(row["file"]).resolve(), bg=bg, fg=fg,
        size=rng.choice([22, 30, 42, 56, 72]),
        leading=rng.choice([1.2, 1.5, 1.9]),
        dir="rtl" if (script in RTL_SCRIPTS and not legacy) else "ltr",
        text=text)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False,
                                     dir=task["tmp_dir"]) as fh:
        shot = Path(fh.name)
    try:
        if not screenshot(page, shot, dpr=rng.choice([1.0, 1.5, 2.0]),
                          height=700):
            return []
        full = Image.open(shot).convert("RGB")
    finally:
        shot.unlink(missing_ok=True)

    img_dir = task["img_dir"]
    out = []
    for k, crop in enumerate(ink_crops(full, rng, crops_per_page)):
        crop = recompress(crop, rng)
        name = f"{page_id:06d}_{k}.png"
        crop.save(img_dir / name)
        out.append({
            "image": name, "file": row["file"],
            "family": row["family"],
            "family_idx": sampler.labels.family_to_idx[row["family"]],
            "script": script,
            "script_idx": sampler.labels.script_to_idx[script],
            "weight": weight_to_target(float(row["weight_class"])),
            "width": 0.5,
            "italic": float(bool(row["is_italic"])),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-file", type=int, default=8)
    ap.add_argument("--crops", type=int, default=3)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--script", default=None,
                    help="force one script (latin OOD eval set)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    out_dir = args.out
    sampler = build_sampler(split=args.split)
    df = sampler.df.head(args.limit) if args.limit else sampler.df
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tasks = []
        page_id = 0
        for _, row in df.iterrows():
            for _ in range(args.per_file):
                tasks.append({"row": row, "page_id": page_id,
                              "crops": args.crops, "sampler": sampler,
                              "seed": args.seed, "img_dir": img_dir,
                              "tmp_dir": tmp_dir, "split": args.split,
                              "force_script": args.script})
                page_id += 1

        rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for page_rows in tqdm(ex.map(render_page, tasks),
                                  total=len(tasks), desc="real-train chrome"):
                rows.extend(page_rows)

    with open(out_dir / "labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    sampler.labels.save(out_dir / "label_map.json")
    print(f"{len(rows)} real crops from {len(tasks)} pages -> {out_dir}")


if __name__ == "__main__":
    main()
