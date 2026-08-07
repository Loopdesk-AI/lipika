"""Phase 1: build the master font manifest with cmap-verified script coverage.

For every downloaded .ttf/.otf:
  - name table: family / subfamily / full / postscript names
  - OS/2: usWeightClass, usWidthClass; head/post: italic flags
  - fvar: variable axes (wght/wdth ranges), is_variable
  - cmap: per-script Unicode-block coverage -> verified script list (D1 fix)
  - gf_meta.json + METADATA.pb: declared subsets, category, license
  - asset URLs: Google Fonts specimen page + Fontsource WOFF2 guess (verified later)

Output: CSV manifest + console summary per script.

Usage:
  python -m fontrecog.data.build_manifest --fonts data/fonts/google \
      --out data/manifest/fonts_manifest.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from fontTools.ttLib import TTFont
from tqdm import tqdm

from fontrecog.data.constants import (
    FONT_FILE_EXTS,
    SCRIPT_BLOCKS,
    SCRIPT_MIN_CODEPOINTS,
)
from fontrecog.data.legacy_encodings import encoding_glyph_chars

WEIGHT_BUCKETS = {
    100: "Thin", 200: "ExtraLight", 300: "Light", 400: "Regular", 500: "Medium",
    600: "SemiBold", 700: "Bold", 800: "ExtraBold", 900: "Black",
}


def legacy_glyph_coverage(font_path: Path, encoding: str) -> float:
    """Fraction of the encoding's glyph codes present in the font cmap."""
    needed = {ord(c) for c in encoding_glyph_chars(encoding)}
    font = TTFont(font_path, lazy=True, fontNumber=0)
    try:
        cps = set(font.getBestCmap().keys())
    except Exception:
        cps = set()
    finally:
        font.close()
    return len(needed & cps) / len(needed) if needed else 0.0


def nearest_weight_bucket(weight: int) -> str:
    return WEIGHT_BUCKETS[min(WEIGHT_BUCKETS, key=lambda k: abs(k - weight))]


def parse_metadata_pb(path: Path) -> dict:
    """Minimal text-proto field extraction (license/category) without protobuf."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    text = path.read_text(encoding="utf-8", errors="replace")
    for key in ("license", "category"):
        m = re.search(rf'^{key}:\s*"([^"]+)"', text, re.MULTILINE)
        if m:
            out[key] = m.group(1)
    return out


def cmap_script_coverage(cmap_codepoints: set[int]) -> dict[str, int]:
    counts = {}
    for script, blocks in SCRIPT_BLOCKS.items():
        n = sum(1 for cp in cmap_codepoints for lo, hi in blocks if lo <= cp <= hi)
        counts[script] = n
    return counts


def name_record(font: TTFont, *ids: int) -> str:
    name_table = font["name"]
    for name_id in ids:
        rec = name_table.getDebugName(name_id)
        if rec:
            return rec
    return ""


def inspect_font(path: Path) -> dict:
    font = TTFont(path, lazy=True, fontNumber=0)
    row: dict[str, object] = {"file": str(path)}
    row["name_family"] = name_record(font, 16, 1)
    row["name_subfamily"] = name_record(font, 17, 2)
    row["name_full"] = name_record(font, 4)
    row["name_postscript"] = name_record(font, 6)

    os2 = font["OS/2"] if "OS/2" in font else None
    row["weight_class"] = int(os2.usWeightClass) if os2 else 400
    row["width_class"] = int(os2.usWidthClass) if os2 else 5
    row["weight_bucket"] = nearest_weight_bucket(int(row["weight_class"]))

    italic = False
    if os2 is not None:
        italic = bool(os2.fsSelection & 0x01)
    if "post" in font and not italic:
        italic = float(font["post"].italicAngle or 0) != 0
    row["is_italic"] = italic

    axes = []
    if "fvar" in font:
        for axis in font["fvar"].axes:
            axes.append(
                {"tag": axis.axisTag, "min": axis.minValue, "max": axis.maxValue,
                 "default": axis.defaultValue}
            )
    row["is_variable"] = bool(axes)
    row["axes"] = json.dumps(axes) if axes else ""

    try:
        cmap = font.getBestCmap()
        codepoints = set(cmap.keys())
    except Exception:
        codepoints = set()
    coverage = cmap_script_coverage(codepoints)
    verified = sorted(
        s for s, n in coverage.items() if n >= SCRIPT_MIN_CODEPOINTS[s]
    )
    row["verified_scripts"] = ",".join(verified)
    row["coverage_counts"] = json.dumps({s: n for s, n in coverage.items() if n})
    font.close()
    return row


def fontsource_woff2_url(family: str, subset: str, weight: int, italic: bool) -> str:
    fs_id = re.sub(r"[^a-z0-9]+", "-", family.lower()).strip("-")
    style = "italic" if italic else "normal"
    return (
        f"https://cdn.jsdelivr.net/fontsource/fonts/{fs_id}@latest/"
        f"{subset}-{weight}-{style}.woff2"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fonts", type=Path, nargs="+",
        default=[Path("data/fonts/google"), Path("data/fonts/instances"),
                 Path("data/fonts/extra"), Path("data/fonts/legacy")],
    )
    parser.add_argument("--out", type=Path, default=Path("data/manifest/fonts_manifest.csv"))
    args = parser.parse_args()

    rows = []
    fam_dirs = sorted(
        d
        for root in args.fonts
        if root.exists()
        for d in root.iterdir()
        if d.is_dir()
    )
    for fam_dir in tqdm(fam_dirs, unit="family"):
        gf_meta = {}
        meta_path = fam_dir / "gf_meta.json"
        if meta_path.exists():
            gf_meta = json.loads(meta_path.read_text())
        pb_meta = parse_metadata_pb(fam_dir / "METADATA.pb")
        family = gf_meta.get("family", fam_dir.name)
        declared_scripts = gf_meta.get("scripts", [])

        for font_path in sorted(fam_dir.iterdir()):
            if not font_path.name.lower().endswith(FONT_FILE_EXTS):
                continue
            try:
                row = inspect_font(font_path)
            except Exception as exc:
                rows.append({"file": str(font_path), "family": family, "error": str(exc)})
                continue
            row["family"] = family
            row["source"] = gf_meta.get("source", "google_fonts")
            row["encoding"] = gf_meta.get("encoding", "unicode")
            row["is_instance"] = ".wght" in font_path.name
            row["license"] = pb_meta.get("license", gf_meta.get("license", "OFL"))
            row["hostable"] = bool(gf_meta.get("hostable", True))
            row["category"] = pb_meta.get("category", gf_meta.get("category", ""))
            row["declared_scripts"] = ",".join(declared_scripts)
            verified = set(row["verified_scripts"].split(",")) - {""}
            declared = set(declared_scripts)
            if row["encoding"] != "unicode":
                # Legacy glyph-coded font: the Unicode-block cmap check is
                # meaningless here — Win-1252-ish cmaps fake-verify as
                # `latin` (landmine exposed once the latin class landed in
                # Phase 8). Always verify the converter's output glyph
                # codes instead.
                frac = legacy_glyph_coverage(font_path, row["encoding"])
                row["legacy_glyph_coverage"] = round(frac, 3)
                verified = declared if frac >= 0.6 else set()
                row["verified_scripts"] = ",".join(sorted(verified))
            row["script_mismatch"] = ",".join(sorted(declared - verified))
            primary_subset = declared_scripts[0] if declared_scripts else "latin"
            gf_subset = {"odia": "oriya", "ol_chiki": "ol-chiki",
                         "meetei_mayek": "meetei-mayek",
                         "perso_arabic": "arabic"}.get(primary_subset, primary_subset)
            if row["encoding"] != "unicode":
                # Legacy fonts have no CDN hosting; keep only their source page.
                row["woff2_url"] = ""
                row["source_page"] = gf_meta.get("source_page", "")
            else:
                row["woff2_url"] = fontsource_woff2_url(
                    family, gf_subset, int(row["weight_class"]), bool(row["is_italic"])
                )
                row["source_page"] = gf_meta.get(
                    "source_page",
                    "https://fonts.google.com/specimen/" + family.replace(" ", "+"),
                )
            row["error"] = ""
            rows.append(row)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    ok = df[df["error"] == ""] if "error" in df else df
    print(f"\nManifest: {args.out}  ({len(df)} files, {df['family'].nunique()} families)")
    errs = df[df.get("error", "") != ""]
    if len(errs):
        print(f"Parse errors: {len(errs)}  e.g. {errs['file'].head(3).tolist()}")

    print("\nVerified-coverage font files per script:")
    counts: dict[str, set] = {}
    file_counts: dict[str, int] = {}
    for _, r in ok.iterrows():
        for s in str(r["verified_scripts"]).split(","):
            if s:
                counts.setdefault(s, set()).add(r["family"])
                file_counts[s] = file_counts.get(s, 0) + 1
    for s in sorted(counts):
        print(f"  {s:14s} {len(counts[s]):4d} families  {file_counts[s]:5d} files")

    mismatches = ok[ok["script_mismatch"] != ""]
    print(f"\nDeclared-but-unverified script rows (D1 catch): {len(mismatches)}")
    if len(mismatches):
        print(mismatches[["family", "file", "script_mismatch"]].head(10).to_string(index=False))

    n_var = int(ok["is_variable"].sum()) if "is_variable" in ok else 0
    print(f"\nVariable fonts: {n_var} files")


if __name__ == "__main__":
    main()
