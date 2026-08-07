"""Phase 1 / D2: instantiate variable fonts into static weight instances.

For every variable font in the manifest with a `wght` axis, pin wght at each
multiple of 100 inside the axis range (all other axes at default), skipping
weights the family already covers with static files. Instances land in
data/fonts/instances/<family_slug>/ together with copies of gf_meta.json and
METADATA.pb so build_manifest can treat them like any other family dir.

Usage:
  python -m fontrecog.data.instance_variable_fonts \
      --manifest data/manifest/fonts_manifest.csv --out data/fonts/instances
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
from fontTools import ttLib
from fontTools.varLib import instancer
from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest/fonts_manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/fonts/instances"))
    args = parser.parse_args()

    df = pd.read_csv(args.manifest).fillna("")
    df = df[df["error"] == ""] if "error" in df else df

    static_weights: dict[tuple[str, bool], set[int]] = {}
    for _, r in df[df["is_variable"] == False].iterrows():  # noqa: E712
        key = (r["family"], bool(r["is_italic"]))
        static_weights.setdefault(key, set()).add(int(r["weight_class"]))

    var_rows = df[(df["is_variable"] == True)]  # noqa: E712
    made, skipped, failed = 0, 0, []

    for _, r in tqdm(var_rows.iterrows(), total=len(var_rows), unit="vf"):
        axes = {a["tag"]: a for a in json.loads(r["axes"])}
        if "wght" not in axes:
            skipped += 1
            continue
        lo, hi = int(axes["wght"]["min"]), int(axes["wght"]["max"])
        targets = [w for w in range(100, 1000, 100) if lo <= w <= hi]
        covered = static_weights.get((r["family"], bool(r["is_italic"])), set())
        targets = [w for w in targets if w not in covered]
        if not targets:
            skipped += 1
            continue

        src = Path(r["file"])
        fam_dir = args.out / src.parent.name
        fam_dir.mkdir(parents=True, exist_ok=True)
        for meta_name in ("gf_meta.json", "METADATA.pb"):
            meta_src = src.parent / meta_name
            if meta_src.exists() and not (fam_dir / meta_name).exists():
                shutil.copy(meta_src, fam_dir / meta_name)

        for w in targets:
            dest = fam_dir / f"{src.stem}.wght{w}.ttf"
            if dest.exists():
                made += 1
                continue
            try:
                font = ttLib.TTFont(src)
                pins = {tag: a["default"] for tag, a in axes.items()}
                pins["wght"] = w
                instancer.instantiateVariableFont(
                    font, pins, inplace=True, updateFontNames=True
                )
                font["OS/2"].usWeightClass = w
                font.save(dest)
                made += 1
            except Exception as exc:
                failed.append((str(src), w, str(exc)))
            finally:
                try:
                    font.close()
                except Exception:
                    pass

    print(f"instances written: {made} | vf skipped: {skipped} | failures: {len(failed)}")
    if failed:
        print("sample failures:", failed[:5])


if __name__ == "__main__":
    main()
