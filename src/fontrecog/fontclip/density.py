"""P0b density signal: measured ink density -> `heavy` floor.

Single-weight black display fonts (Modak-class) carry weight_class 400, so
neither the programmatic pass nor the VLM reliably flags them as heavy —
the exact blind spot the Srijika ultra-black investigation mapped. This
pass renders each family's display sample and measures bbox ink fraction;
high-density families get a `heavy` floor in fusion.

Usage:
  python -m fontrecog.fontclip.density [--out data/fontclip/density.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fontrecog.data.legacy_encodings import convert
from fontrecog.render.engine import ensure_raqm, render_line
from fontrecog.render.proof_sheets import pick_family_file
from fontrecog.render.samples import SAMPLES


def line_density(row, text: str) -> float | None:
    enc = str(row.get("encoding", "") or "unicode")
    legacy = enc != "unicode"
    try:
        img = render_line(row["file"], convert(text, enc) if legacy else text,
                          px=96, pad=4, strict_coverage=False,
                          layout="basic" if legacy else "raqm")
    except Exception:
        return None
    a = np.asarray(img.convert("L"))
    ink = a < 128
    if not ink.any():
        return None
    ys, xs = np.where(ink)
    area = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
    return float(ink.sum()) / float(area)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path,
                    default=Path("data/manifest/fonts_manifest.csv"))
    ap.add_argument("--out", type=Path,
                    default=Path("data/fontclip/density.json"))
    args = ap.parse_args()

    ensure_raqm()
    df = pd.read_csv(args.manifest).fillna("")
    if "error" in df:
        df = df[df["error"] == ""]
    out = {}
    for fam, rows in df.groupby("family"):
        row = pick_family_file(rows)
        scripts = [s for s in str(row["verified_scripts"]).split(",")
                   if s and s != "latin"] or ["latin"]
        text = SAMPLES.get(scripts[0], SAMPLES["latin"])[0]
        d = line_density(row, text)
        if d is not None:
            out[fam] = round(d, 4)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    v = sorted(out.values())
    print(f"{len(out)} families -> {args.out}; "
          f"p50 {v[len(v)//2]:.3f} p90 {v[int(len(v)*.9)]:.3f} "
          f"p99 {v[int(len(v)*.99)]:.3f} max {v[-1]:.3f}")


if __name__ == "__main__":
    main()
