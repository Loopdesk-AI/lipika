"""P0b programmatic attribute labels from the fonts manifest.

Family-level scores 0-100 derived from deterministic metadata: weight/width
classes (static + variable axes), italic flags, name hints, and category.
Category-derived scores are soft priors the VLM pass may override; the
`deterministic` list marks attrs whose fused value is clamped to this source.

Usage:
  python -m fontrecog.fontclip.labels [--manifest ...] [--out data/fontclip]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# attrs whose programmatic value wins fusion (metadata is authoritative);
# serif/sans-serif only score for SERIF/SANS_SERIF categories or name hits,
# so other categories still fall through to the VLM.
DETERMINISTIC = ["heavy", "thin", "condensed", "wide", "monospace", "slanted",
                 "serif", "sans-serif"]

CATEGORY_PRIORS = {
    "DISPLAY": {"display-poster": 80, "attention-grabbing": 65},
    "HANDWRITING": {"calligraphic": 85, "casual": 70},
    "LEGACY_DTP": {"retro-DTP": 75, "nostalgic": 55},
    "SERIF": {"high-contrast": 60, "book-text": 60, "serif": 85,
              "sans-serif": 5},
    "SANS_SERIF": {"monolinear": 60, "sans-serif": 85, "serif": 8},
}


def _axis_range(rows: pd.DataFrame, tag: str) -> tuple[float, float] | None:
    lo, hi = None, None
    for a in rows["axes"]:
        if not a:
            continue
        for d in json.loads(a):
            if d.get("tag") == tag:
                lo = d["min"] if lo is None else min(lo, d["min"])
                hi = d["max"] if hi is None else max(hi, d["max"])
    return None if lo is None else (lo, hi)


def family_scores(rows: pd.DataFrame) -> dict[str, int]:
    s: dict[str, int] = {}
    wmin = float(rows["weight_class"].min())
    wmax = float(rows["weight_class"].max())
    wr = _axis_range(rows, "wght")
    if wr:
        wmin, wmax = min(wmin, wr[0]), max(wmax, wr[1])
    if wmax >= 900:
        s["heavy"] = 90
    elif wmax >= 800:
        s["heavy"] = 80
    elif wmax >= 700:
        s["heavy"] = 65
    if wmin <= 100:
        s["thin"] = 90
    elif wmin <= 200:
        s["thin"] = 80
    elif wmin <= 300:
        s["thin"] = 65

    dmin = float(rows["width_class"].min())
    dmax = float(rows["width_class"].max())
    dr = _axis_range(rows, "wdth")
    if dr:  # wdth axis is percent of normal (100 = normal)
        dmin = min(dmin, 1 + (dr[0] - 50) / 12.5)
        dmax = max(dmax, 1 + (dr[1] - 50) / 12.5)
    if dmin <= 3:
        s["condensed"] = 80
    elif dmin <= 4:
        s["condensed"] = 60
    if dmax >= 7:
        s["wide"] = 80
    elif dmax >= 6:
        s["wide"] = 60

    if rows["is_italic"].astype(bool).any():
        s["slanted"] = 70
    fam = str(rows["family"].iloc[0])
    if "mono" in fam.lower().replace(" ", ""):
        s["monospace"] = 95
    # name is authoritative for serif class ("sans" first: names carry one)
    if "sans" in fam.lower():
        s["sans-serif"], s["serif"] = 90, 8
    elif "serif" in fam.lower():
        s["serif"], s["sans-serif"] = 90, 5

    cat = rows["category"].mode().iloc[0] if len(rows["category"].mode()) else ""
    for k, v in CATEGORY_PRIORS.get(str(cat), {}).items():
        s[k] = max(s.get(k, 0), v)
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path,
                    default=Path("data/manifest/fonts_manifest.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/fontclip"))
    args = ap.parse_args()

    df = pd.read_csv(args.manifest).fillna("")
    if "error" in df:
        df = df[df["error"] == ""]
    out = {
        fam: family_scores(rows)
        for fam, rows in df.groupby("family")
    }
    args.out.mkdir(parents=True, exist_ok=True)
    p = args.out / "attr_programmatic.json"
    p.write_text(json.dumps(
        {"deterministic": DETERMINISTIC, "families": out},
        ensure_ascii=False, indent=1))
    n_attr = sum(len(v) for v in out.values())
    print(f"{len(out)} families, {n_attr} programmatic scores -> {p}")


if __name__ == "__main__":
    main()
