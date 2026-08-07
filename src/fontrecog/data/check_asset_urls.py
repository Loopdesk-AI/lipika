"""Phase 1: verify hosted WOFF2 URLs for every manifest (family, weight, style).

The manifest's `woff2_url` values are *guesses* (Fontsource path convention).
This job verifies each unique key and resolves fallbacks:

  1. Fontsource CDN  https://cdn.jsdelivr.net/fontsource/fonts/... (HEAD)
  2. Google css2 API resolved to fonts.gstatic.com (per-subset @font-face)
  3. none            -> needs self-hosting (OFL allows it; Phase 7 backlog)

Output: data/manifest/asset_urls.csv keyed by (family, subset, weight, italic)
with the first URL that answered 200, its provider, and the HTTP status seen.

Usage:
  python -m fontrecog.data.check_asset_urls [--manifest ...] [--workers 12]
"""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

CSS2_URL = "https://fonts.googleapis.com/css2"
# css2 serves woff2 only to browsers it recognises.
CHROME_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_FACE_RE = re.compile(
    r"/\*\s*(?P<subset>[\w-]+)\s*\*/\s*@font-face\s*{[^}]*?"
    r"url\((?P<url>https://fonts\.gstatic\.com/[^)]+\.woff2)\)",
    re.S,
)


def head_ok(session: requests.Session, url: str) -> int:
    try:
        resp = session.head(url, timeout=15, allow_redirects=True)
        if resp.status_code == 405:  # some CDNs refuse HEAD
            resp = session.get(url, timeout=15, stream=True)
            resp.close()
        return resp.status_code
    except requests.RequestException:
        return -1


def gstatic_url(session: requests.Session, family: str, subset: str,
                weight: int, italic: bool) -> str:
    params = {
        "family": f"{family}:ital,wght@{int(italic)},{weight}",
        "display": "swap",
    }
    try:
        resp = session.get(CSS2_URL, params=params, timeout=15,
                           headers={"User-Agent": CHROME_UA})
        if resp.status_code != 200:
            return ""
        faces = {m["subset"]: m["url"] for m in _FACE_RE.finditer(resp.text)}
        return faces.get(subset) or next(iter(faces.values()), "")
    except requests.RequestException:
        return ""


def fontsource_api_url(session: requests.Session, family: str, subset: str,
                       weight: int, italic: bool) -> str:
    """Snap to the nearest weight/style/subset Fontsource actually hosts.

    Handles legacy OS/2 quirks (ExtraLight shipped as 250/275 in the TTF but
    canonically hosted as 200) and pseudo-italic flags on upright-only fonts.
    """
    fs_id = re.sub(r"[^a-z0-9]+", "-", family.lower()).strip("-")
    try:
        resp = session.get(f"https://api.fontsource.org/v1/fonts/{fs_id}",
                           timeout=15)
        if resp.status_code != 200:
            return ""
        meta = resp.json()
        weights, styles = meta.get("weights") or [], meta.get("styles") or []
        subsets = meta.get("subsets") or []
        if not weights:
            return ""
        w = min(weights, key=lambda x: abs(x - weight))
        style = "italic" if italic and "italic" in styles else "normal"
        sub = subset if subset in subsets else (subsets[0] if subsets else "latin")
        return (f"https://cdn.jsdelivr.net/fontsource/fonts/{fs_id}@latest/"
                f"{sub}-{w}-{style}.woff2")
    except (requests.RequestException, ValueError):
        return ""


def check_key(key: tuple, guess_url: str) -> dict:
    family, subset, weight, italic = key
    base = {"family": family, "subset": subset, "weight": weight,
            "italic": italic}
    session = requests.Session()
    status = head_ok(session, guess_url)
    if status == 200:
        return {**base, "woff2_url": guess_url, "provider": "fontsource",
                "http_status": status}
    snapped = fontsource_api_url(session, family, subset, weight, italic)
    if snapped and snapped != guess_url and head_ok(session, snapped) == 200:
        return {**base, "woff2_url": snapped, "provider": "fontsource_snapped",
                "http_status": 200}
    fallback = gstatic_url(session, family, subset, weight, italic)
    if fallback and head_ok(session, fallback) == 200:
        return {**base, "woff2_url": fallback, "provider": "gstatic",
                "http_status": 200}
    return {**base, "woff2_url": "", "provider": "none", "http_status": status}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/manifest/fonts_manifest.csv"))
    parser.add_argument("--out", type=Path,
                        default=Path("data/manifest/asset_urls.csv"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    df = pd.read_csv(args.manifest).fillna("")
    df = df[df["error"] == ""]
    df["weight_class"] = df["weight_class"].astype(int)
    df["is_italic"] = df["is_italic"].astype(bool)

    keys: dict[tuple, str] = {}
    for _, r in df.iterrows():
        subset = re.search(r"/([\w-]+)-\d+-(?:normal|italic)\.woff2$",
                           r["woff2_url"])
        key = (r["family"], subset.group(1) if subset else "latin",
               r["weight_class"], r["is_italic"])
        keys.setdefault(key, r["woff2_url"])

    print(f"{len(keys)} unique (family, subset, weight, style) keys "
          f"from {len(df)} manifest rows")

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(check_key, k, u): k for k, u in keys.items()}
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if i % 100 == 0:
                print(f"  checked {i}/{len(keys)}")

    out = pd.DataFrame(rows).sort_values(["family", "weight", "italic"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    by = out["provider"].value_counts().to_dict()
    print(f"\nresolved: {by}  ->  {args.out}")
    missing = out[out["provider"] == "none"]["family"].unique()
    if len(missing):
        print(f"families needing self-hosted WOFF2 ({len(missing)}): "
              f"{sorted(missing)[:12]}{' …' if len(missing) > 12 else ''}")


if __name__ == "__main__":
    main()
