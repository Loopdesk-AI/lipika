"""Phase 6 R1: real-rasterizer eval set via headless Chrome (plan.md D5/Q12).

PIL/FreeType renders the training data; Chrome uses CoreText (macOS) — a
genuinely different production rasterizer + shaping stack, so this measures
the synthetic→real domain gap with exact ground truth.

Per training file: a small HTML page with @font-face pointing at the local
font file, val-pool text at random (font-size, device-scale-factor) combos
→ full-page screenshot → random 224² crops → optional JPEG/WebP recompress.

    .venv/bin/python -m fontrecog.eval.build_real_r1 --per-file 2 --crops 2

Output: data/real_r1/images/*.png + labels.csv (val_shards schema).
Legacy (KrutiDev) fonts get converter-output text; the glyph codes are
cp1252-ish chars Chrome renders verbatim through the font's cmap.
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from fontrecog.data.legacy_encodings import convert
from fontrecog.dataset.labels import weight_to_target
from fontrecog.dataset.synthesis import build_sampler
from fontrecog.render.samples import RTL_SCRIPTS

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_DIR = Path("data/real_r1")

PAGE = """<!doctype html><meta charset="utf-8"><style>
@font-face {{ font-family: "T"; src: url("file://{font_path}"); }}
body {{ margin: 0; background: {bg}; }}
div {{
  font-family: "T"; font-size: {size}px; color: {fg};
  padding: 24px; line-height: {leading}; direction: {dir}; width: 900px;
  word-wrap: break-word;
}}
</style><div>{text}</div>"""


def screenshot(html_text: str, out_png: Path, dpr: float, height: int) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as fh:
        fh.write(html_text)
        page = fh.name
    try:
        r = subprocess.run(
            [CHROME, "--headless=new", f"--screenshot={out_png}",
             f"--window-size=960,{height}",
             f"--force-device-scale-factor={dpr}",
             "--hide-scrollbars", "--disable-gpu", "--no-first-run",
             f"file://{page}"],
            capture_output=True, timeout=30)
        return out_png.exists() and r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        Path(page).unlink(missing_ok=True)


def ink_crops(img: Image.Image, rng: random.Random, n: int,
              size: int = 224) -> list[Image.Image]:
    """Random crops that contain ink (std threshold, best-of fallback)."""
    w, h = img.size
    if w < size or h < size:
        return []
    out = []
    for _ in range(n):
        best = None
        for _ in range(10):
            x, y = rng.randint(0, w - size), rng.randint(0, h - size)
            c = img.crop((x, y, x + size, y + size))
            std = float(np.asarray(c.convert("L"), dtype=np.float32).std())
            if best is None or std > best[0]:
                best = (std, c)
            if std > 20:
                break
        if best and best[0] > 8:  # reject blank crops entirely
            out.append(best[1])
    return out


def recompress(img: Image.Image, rng: random.Random) -> Image.Image:
    roll = rng.random()
    if roll < 0.4:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(50, 92))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if roll < 0.6:
        buf = io.BytesIO()
        img.save(buf, "WEBP", quality=rng.randint(50, 90))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    return img


PALETTES = [("#111", "#fff"), ("#000", "#f5f0e8"), ("#222", "#e8eef5"),
            ("#eee", "#171717"), ("#333", "#fffbe6")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-file", type=int, default=2, help="pages per font file")
    ap.add_argument("--crops", type=int, default=2, help="crops per page")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N files")
    args = ap.parse_args()

    sampler = build_sampler(split="val")
    df = sampler.df
    if args.limit:
        df = df.head(args.limit)
    img_dir = OUT_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows, counter, failures = [], 0, 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="R1 chrome"):
        rng = random.Random(f"{args.seed}:{row['file']}")
        scripts = [s for s in str(row["verified_scripts"]).split(",")
                   if s in sampler.texts.pools]
        if not scripts:
            continue
        script = rng.choice(scripts)
        encoding = str(row["encoding"] or "unicode")
        legacy = encoding != "unicode"

        for _page_i in range(args.per_file):
            words = [sampler.texts.sample(script, "val", rng)
                     for _ in range(rng.randint(3, 6))]
            text = "<br>".join(html.escape(convert(w, encoding)) for w in words)
            fg, bg = rng.choice(PALETTES)
            page = PAGE.format(
                font_path=Path(row["file"]).resolve(), bg=bg, fg=fg,
                size=rng.choice([22, 30, 42, 56, 72]),
                leading=rng.choice([1.2, 1.5, 1.9]),
                dir="rtl" if (script in RTL_SCRIPTS and not legacy) else "ltr",
                text=text)
            shot = img_dir / f"_page_{counter:06d}.png"
            if not screenshot(page, shot, dpr=rng.choice([1.0, 1.5, 2.0]),
                              height=700):
                failures += 1
                continue
            full = Image.open(shot).convert("RGB")
            for crop in ink_crops(full, rng, args.crops):
                crop = recompress(crop, rng)
                name = f"{counter:06d}.png"
                crop.save(img_dir / name)
                rows.append({
                    "image": name, "file": row["file"],
                    "family": row["family"],
                    "family_idx": sampler.labels.family_to_idx[row["family"]],
                    "script": script,
                    "script_idx": sampler.labels.script_to_idx[script],
                    "weight": weight_to_target(float(row["weight_class"])),
                    "width": 0.5,
                    "italic": float(bool(row["is_italic"])),
                })
                counter += 1
            shot.unlink(missing_ok=True)

    with open(OUT_DIR / "labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    sampler.labels.save(OUT_DIR / "label_map.json")
    print(f"{counter} R1 crops ({failures} page failures) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
