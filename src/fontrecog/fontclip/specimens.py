"""P0b specimen sheets: one PNG per family for VLM attribute scoring.

Layout per sheet (white bg, black ink): a large display line, a smaller
sentence line, and — when the family covers several scripts — one extra
line in a second script. Text comes from the shaping-stress SAMPLES used
by the proof sheets, so legacy (krutidev010) families render through the
same conversion path.

Usage:
  python -m fontrecog.fontclip.specimens [--out data/fontclip/specimens]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from fontrecog.data.legacy_encodings import convert
from fontrecog.render.engine import ensure_raqm, render_line
from fontrecog.render.proof_sheets import pick_family_file
from fontrecog.render.samples import RTL_SCRIPTS, SAMPLES

MARGIN = 24
GAP = 18
SHEET_W = 1024


def _line(row, text: str, px: int) -> Image.Image | None:
    enc = str(row.get("encoding", "") or "unicode")
    legacy = enc != "unicode"
    script_dir = None
    try:
        return render_line(
            row["file"],
            convert(text, enc) if legacy else text,
            px=px, pad=8,
            direction=script_dir,
            strict_coverage=False,
            layout="basic" if legacy else "raqm",
        )
    except Exception:
        return None


def specimen(row, scripts: list[str]) -> Image.Image | None:
    lines: list[Image.Image] = []
    primary = scripts[0]
    texts = SAMPLES.get(primary, SAMPLES["latin"])
    img = _line(row, texts[0], 96)
    if img is not None:
        lines.append(img)
    img = _line(row, " ".join(texts[1:3]) or texts[0], 44)
    if img is not None:
        lines.append(img)
    if len(scripts) > 1 and scripts[1] in SAMPLES:
        img = _line(row, SAMPLES[scripts[1]][0], 44)
        if img is not None:
            lines.append(img)
    if not lines:
        return None
    h = MARGIN * 2 + sum(im.height for im in lines) + GAP * (len(lines) - 1)
    sheet = Image.new("RGB", (SHEET_W, h), (255, 255, 255))
    y = MARGIN
    for im in lines:
        if im.width > SHEET_W - 2 * MARGIN:
            r = (SHEET_W - 2 * MARGIN) / im.width
            im = im.resize((SHEET_W - 2 * MARGIN, max(1, int(im.height * r))),
                           Image.LANCZOS)
        sheet.paste(im, (MARGIN, y))
        y += im.height + GAP
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path,
                    default=Path("data/manifest/fonts_manifest.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/fontclip/specimens"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ensure_raqm()
    df = pd.read_csv(args.manifest).fillna("")
    if "error" in df:
        df = df[df["error"] == ""]
    args.out.mkdir(parents=True, exist_ok=True)

    meta, fails = {}, []
    fams = sorted(df["family"].unique())
    if args.limit:
        fams = fams[: args.limit]
    for fam in fams:
        rows = df[df["family"] == fam]
        row = pick_family_file(rows)
        scripts = [s for s in str(row["verified_scripts"]).split(",")
                   if s and s != "latin"] or ["latin"]
        # RTL primary renders fine; note direction for the record
        img = specimen(row, scripts)
        if img is None:
            fails.append(fam)
            continue
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in fam)
        img.save(args.out / f"{safe}.png")
        meta[fam] = {"file": f"{safe}.png", "scripts": scripts,
                     "source_font": str(row["file"]),
                     "rtl": scripts[0] in RTL_SCRIPTS}
    (args.out / "index.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"rendered {len(meta)}/{len(fams)} families -> {args.out}; "
          f"failed: {fails if fails else 'none'}")


if __name__ == "__main__":
    main()
