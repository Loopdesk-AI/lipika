"""Phase 8: self-host WOFF2 for families with no working hosted URL.

38 KrutiDev legacy families + 9 Lohit variants have woff2_url=null / 404 in
asset_urls.csv (user bug report #1 surfaced this). Convert their corpus TTFs
to WOFF2 and register URLs served by the Modal app's /font endpoint
(modal_serve.py, `fontrecog-assets` Volume).

    .venv/bin/python -m fontrecog.data.selfhost_woff2
    modal volume put fontrecog-assets data/fonts/woff2_selfhost /woff2

Idempotent: re-running refreshes files + rows in place.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from fontTools.ttLib import TTFont

MANIFEST = Path("data/manifest/fonts_manifest.csv")
ASSET_URLS = Path("data/manifest/asset_urls.csv")
OUT_DIR = Path("data/fonts/woff2_selfhost")

# fontrecog-serve font endpoint (query param f=<file>)
BASE_URL = ("https://loopdesk-ai--fontrecog-serve-fontrecogservice-font"
            ".modal.run/?f=")

# canonical script -> asset_urls subset naming (matches fontsource tags)
SUBSET_NAME = {"odia": "oriya", "ol_chiki": "ol-chiki",
               "meetei_mayek": "meetei-mayek", "perso_arabic": "arabic"}


def slugify(family: str, weight: int, italic: bool) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", family.lower()).strip("-")
    return f"{s}-{weight}{'-italic' if italic else ''}.woff2"


def main() -> None:
    m = pd.read_csv(MANIFEST).fillna("")
    u = pd.read_csv(ASSET_URLS)
    have_ok = set(u[u["http_status"] == 200]["family"])

    need = m[(m["error"] == "") & (~m["family"].isin(have_ok))
             & (~m["is_variable"].astype(bool))]
    if "hostable" in m.columns:
        # proprietary corpus fonts (e.g. Microsoft Mangal/Nirmala UI) are
        # trained on but never redistributed — no WOFF2, woff2_url stays null
        blocked = set(m[m["hostable"].astype(str).str.lower() == "false"]["family"])
        if blocked:
            print(f"  hostable=false, skipping {len(blocked)} families: "
                  f"{sorted(blocked)[:6]}{' …' if len(blocked) > 6 else ''}")
        need = need[~need["family"].isin(blocked)]
    need = need.drop_duplicates(subset=["family", "weight_class", "is_italic"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # drop stale non-200 rows for families we now self-host
    u = u[~((u["family"].isin(set(need["family"]))) & (u["http_status"] != 200))]

    new_rows = []
    for _, row in need.iterrows():
        weight = int(row["weight_class"])
        italic = bool(row["is_italic"])
        name = slugify(row["family"], weight, italic)
        font = TTFont(row["file"])
        font.flavor = "woff2"
        font.save(OUT_DIR / name)
        scripts = [s for s in str(row["verified_scripts"]).split(",") if s]
        # prefer the Indic script over the latin companion glyphs
        script = next((s for s in scripts if s != "latin"),
                      scripts[0] if scripts else "latin")
        new_rows.append({
            "family": row["family"],
            "subset": SUBSET_NAME.get(script, script),
            "weight": weight, "italic": italic,
            "woff2_url": BASE_URL + name,
            "provider": "selfhost", "http_status": 200,
        })
        print(f"  {name}  <- {Path(row['file']).name}")

    u = pd.concat([u, pd.DataFrame(new_rows)], ignore_index=True)
    u.to_csv(ASSET_URLS, index=False)
    total_kb = sum(f.stat().st_size for f in OUT_DIR.glob("*.woff2")) // 1024
    print(f"{len(new_rows)} WOFF2 files ({total_kb} KB) -> {OUT_DIR}; "
          f"asset_urls.csv now {len(u)} rows")


if __name__ == "__main__":
    main()
