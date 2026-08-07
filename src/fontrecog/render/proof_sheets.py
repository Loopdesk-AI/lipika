"""Phase 2 QA gate: render per-script proof sheets for visual inspection.

One PNG per script: rows = families (best Regular-ish file), columns = stress
samples. Cells that fail coverage/render checks show ✗ and are logged.

Usage:
  python -m fontrecog.render.proof_sheets --manifest data/manifest/fonts_manifest.csv \
      --out data/proofs [--scripts devanagari,tamil]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from fontrecog.data.legacy_encodings import convert
from fontrecog.render.engine import ensure_raqm, render_line
from fontrecog.render.samples import RTL_SCRIPTS, SAMPLES

CELL_H = 72
LABEL_W = 260
CELL_W = 460
PAD = 8


def pick_family_file(rows: pd.DataFrame) -> pd.Series:
    """Prefer static upright closest to weight 400; fall back to anything."""
    rows = rows.copy()
    rows["rank"] = (
        rows["weight_class"].astype(int).sub(400).abs()
        + rows["is_italic"].astype(bool) * 1000
        + rows["is_variable"].astype(bool) * 100
    )
    return rows.sort_values("rank").iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest/fonts_manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/proofs"))
    parser.add_argument("--scripts", type=str, default="")
    args = parser.parse_args()

    ensure_raqm()
    df = pd.read_csv(args.manifest).fillna("")
    df = df[df["error"] == ""] if "error" in df else df
    args.out.mkdir(parents=True, exist_ok=True)

    scripts = (
        [s for s in args.scripts.split(",") if s]
        if args.scripts
        else sorted(SAMPLES)
    )
    label_font = ImageFont.load_default(size=16)
    failures: list[dict] = []

    for script in scripts:
        samples = SAMPLES[script]
        direction = "rtl" if script in RTL_SCRIPTS else None
        members = df[df["verified_scripts"].str.contains(script, na=False)]
        if members.empty:
            print(f"[{script}] no fonts — skipped")
            continue
        fams = sorted(members["family"].unique())
        sheet_w = LABEL_W + CELL_W * len(samples)
        sheet_h = CELL_H * len(fams) + 40
        sheet = Image.new("RGB", (sheet_w, sheet_h), (250, 250, 250))
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 8), f"{script} — {len(fams)} families", fill=(0, 0, 0), font=label_font)

        for i, fam in enumerate(fams):
            y = 40 + i * CELL_H
            row = pick_family_file(members[members["family"] == fam])
            encoding = str(row.get("encoding", "") or "unicode")
            legacy = encoding != "unicode"
            draw.text((8, y + CELL_H // 3), fam[:30], fill=(20, 20, 20), font=label_font)
            for j, text in enumerate(samples):
                x = LABEL_W + j * CELL_W
                try:
                    cell = render_line(
                        row["file"],
                        convert(text, encoding) if legacy else text,
                        px=40, pad=6,
                        direction=None if legacy else direction,
                        layout="basic" if legacy else "raqm",
                    )
                    if cell.width > CELL_W - 2 * PAD:
                        ratio = (CELL_W - 2 * PAD) / cell.width
                        cell = cell.resize(
                            (CELL_W - 2 * PAD, max(1, int(cell.height * ratio)))
                        )
                    if cell.height > CELL_H - 2 * PAD:
                        ratio = (CELL_H - 2 * PAD) / cell.height
                        cell = cell.resize(
                            (max(1, int(cell.width * ratio)), CELL_H - 2 * PAD)
                        )
                    sheet.paste(cell, (x + PAD, y + PAD))
                except Exception as exc:
                    draw.text((x + PAD, y + CELL_H // 3), "✗", fill=(200, 0, 0), font=label_font)
                    failures.append(
                        {"script": script, "family": fam, "file": row["file"],
                         "text": text, "error": str(exc)[:200]}
                    )
        out_path = args.out / f"proof_{script}.png"
        sheet.save(out_path)
        print(f"[{script}] {len(fams)} families -> {out_path}")

    (args.out / "failures.json").write_text(json.dumps(failures, indent=1, ensure_ascii=False))
    print(f"\nrender failures: {len(failures)} (data/proofs/failures.json)")


if __name__ == "__main__":
    main()
