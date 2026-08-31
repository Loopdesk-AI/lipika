"""P0b stroke-contrast signal: measured thick/thin modulation.

The SERIF/SANS category prior is a weak proxy for stroke contrast: legacy
DTP serifs, reed-pen display faces, and monolinear slabs all break it.
This pass renders each family's display sample, measures the stroke-width
distribution via the ink mask's Euclidean distance transform (widths
sampled on the medial ridge), and maps the p90/p10 width ratio to
`high-contrast` / `monolinear` scores that fusion treats as measured
(deterministic) values.

Usage:
  python -m fontrecog.fontclip.contrast [--out data/fontclip/contrast.json]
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


def stroke_widths(img) -> np.ndarray:
    """Stroke widths (px) sampled on the medial ridge of the ink mask."""
    from scipy import ndimage

    a = np.asarray(img.convert("L"))
    ink = a < 128
    if ink.sum() < 50:
        return np.empty(0)
    dt = ndimage.distance_transform_edt(ink)
    # medial ridge: distance is locally maximal in its 3x3 neighbourhood
    ridge = (dt >= ndimage.maximum_filter(dt, size=3) - 1e-6) & (dt >= 1.0)
    w = 2.0 * dt[ridge]
    # degenerate renders (tofu boxes, fills) produce 2-3 distinct widths
    if len(np.unique(w)) < 5:
        return np.empty(0)
    return w


def contrast_ratio(row, text: str, px: int = 192) -> float | None:
    enc = str(row.get("encoding", "") or "unicode")
    legacy = enc != "unicode"
    try:
        img = render_line(row["file"], convert(text, enc) if legacy else text,
                          px=px, pad=8, strict_coverage=False,
                          layout="basic" if legacy else "raqm")
    except Exception:
        return None
    w = stroke_widths(img)
    if len(w) < 40:
        return None
    lo, hi = np.percentile(w, 5), np.percentile(w, 95)
    if lo <= 0:
        return None
    return float(hi / lo)


def scores(ratio: float) -> dict[str, int]:
    """Map measured p95/p5 stroke-width ratio to attribute scores.

    The 1.55-2.0 midband makes no claim (modulated text faces like Eczar
    or Tiro sit there); fusion falls through to the VLM for those.
    """
    s: dict[str, int] = {}
    if ratio >= 4.0:
        s["high-contrast"] = 90
    elif ratio >= 2.8:
        s["high-contrast"] = 75
    elif ratio >= 2.0:
        s["high-contrast"] = 60
    if ratio <= 1.35:
        s["monolinear"] = 90
    elif ratio <= 1.55:
        s["monolinear"] = 70
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path,
                    default=Path("data/manifest/fonts_manifest.csv"))
    ap.add_argument("--out", type=Path,
                    default=Path("data/fontclip/contrast.json"))
    args = ap.parse_args()

    ensure_raqm()
    df = pd.read_csv(args.manifest).fillna("")
    if "error" in df:
        df = df[df["error"] == ""]
    out: dict[str, dict] = {}
    for fam, rows in df.groupby("family"):
        row = pick_family_file(rows)
        scripts = [s for s in str(row.get("verified_scripts", "")).split(",")
                   if s]
        # prefer the family's non-Latin script; fall back to any covered one
        script = next((s for s in scripts if s in SAMPLES and s != "latin"),
                      next((s for s in scripts if s in SAMPLES),
                           "devanagari"))
        text = SAMPLES[script][0] if script in SAMPLES else "Aa"
        r = contrast_ratio(row, text)
        if r is None:
            continue
        out[str(fam)] = {"ratio": round(r, 3), **scores(r)}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    rs = [v["ratio"] for v in out.values()]
    print(f"{len(out)}/{df['family'].nunique()} families measured -> "
          f"{args.out}; ratio p10 {np.percentile(rs, 10):.2f} "
          f"p50 {np.percentile(rs, 50):.2f} p90 {np.percentile(rs, 90):.2f}")


if __name__ == "__main__":
    main()
