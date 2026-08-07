"""Phase 1: download all Indic-script font families from Google Fonts.

Pipeline:
  1. Fetch the fonts.google.com metadata JSON (family -> subsets/axes/category).
  2. Select families whose subsets intersect TARGET_SUBSETS, plus the Urdu
     allowlist (Perso-Arabic).
  3. Resolve each family to its directory in the google/fonts GitHub repo via
     one recursive git-tree API call (ofl/, apache/, ufl/).
  4. Download all .ttf/.otf files + METADATA.pb per family (parallel, retried).
  5. Write per-family gf_meta.json and a global download_report.json.

Usage:
  python -m fontrecog.data.download_google_fonts --out data/fonts/google [--limit N]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import time
from pathlib import Path

import requests
from tqdm import tqdm

from fontrecog.data.constants import (
    FONT_FILE_EXTS,
    GF_METADATA_URL,
    GF_RAW_BASE,
    GF_TREE_URL,
    TARGET_SUBSETS,
    URDU_FAMILY_ALLOWLIST,
)

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "fontrecog/0.1 (Indic font research pipeline)"


def fetch_gf_metadata() -> list[dict]:
    resp = SESSION.get(GF_METADATA_URL, timeout=60)
    resp.raise_for_status()
    text = resp.text
    # The endpoint prefixes the JSON body with an anti-XSSI guard line.
    start = text.find("{")
    data = json.loads(text[start:])
    families = data["familyMetadataList"]
    if not families:
        raise RuntimeError("familyMetadataList empty — endpoint changed?")
    return families


def select_indic_families(families: list[dict]) -> list[dict]:
    selected = []
    for fam in families:
        subsets = set(fam.get("subsets", []))
        scripts = sorted({TARGET_SUBSETS[s] for s in subsets if s in TARGET_SUBSETS})
        if fam.get("family") in URDU_FAMILY_ALLOWLIST:
            scripts = sorted(set(scripts) | {"perso_arabic"})
        if scripts:
            fam = dict(fam)
            fam["_scripts"] = scripts
            selected.append(fam)
    return selected


def family_slug(family: str) -> str:
    return re.sub(r"[^a-z0-9]", "", family.lower())


def fetch_repo_dirs() -> dict[str, list[str]]:
    """Map family dir (e.g. 'ofl/mukta') -> list of file paths, via one tree call."""
    headers = {}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = SESSION.get(GF_TREE_URL, headers=headers, timeout=120)
    resp.raise_for_status()
    tree = resp.json()
    if tree.get("truncated"):
        raise RuntimeError(
            "google/fonts git tree truncated; set GITHUB_TOKEN or use clone fallback"
        )
    dirs: dict[str, list[str]] = {}
    for entry in tree["tree"]:
        path = entry["path"]
        parts = path.split("/")
        if len(parts) != 3 or parts[0] not in ("ofl", "apache", "ufl"):
            continue
        if entry.get("type") != "blob":
            continue
        dirs.setdefault(f"{parts[0]}/{parts[1]}", []).append(path)
    return dirs


def resolve_family_paths(
    families: list[dict], repo_dirs: dict[str, list[str]]
) -> tuple[dict[str, list[str]], list[str]]:
    by_slug = {}
    for dir_path in repo_dirs:
        by_slug.setdefault(dir_path.split("/")[1], dir_path)
    resolved, missing = {}, []
    for fam in families:
        slug = family_slug(fam["family"])
        dir_path = by_slug.get(slug)
        if dir_path is None:
            missing.append(fam["family"])
            continue
        wanted = [
            p
            for p in repo_dirs[dir_path]
            if p.lower().endswith(FONT_FILE_EXTS) or p.endswith("METADATA.pb")
        ]
        resolved[fam["family"]] = wanted
    return resolved, missing


def download_one(path: str, dest: Path) -> tuple[str, bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return path, True, "cached"
    url = GF_RAW_BASE + requests.utils.quote(path)
    for attempt in range(3):
        try:
            resp = SESSION.get(url, timeout=120)
            if resp.status_code == 200 and resp.content:
                dest.write_bytes(resp.content)
                return path, True, "downloaded"
            last_err = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:  # noqa: PERF203
            last_err = str(exc)
        time.sleep(1.5 * (attempt + 1))
    return path, False, last_err


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/fonts/google"))
    parser.add_argument("--limit", type=int, default=0, help="Pilot: only N families")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    print("[1/4] Fetching Google Fonts metadata…")
    families = fetch_gf_metadata()
    indic = select_indic_families(families)
    indic.sort(key=lambda f: f["family"])
    print(f"      {len(families)} total families → {len(indic)} Indic-supporting")
    if args.limit:
        indic = indic[: args.limit]
        print(f"      pilot mode: limited to {len(indic)}")

    print("[2/4] Fetching google/fonts repo tree…")
    repo_dirs = fetch_repo_dirs()
    resolved, missing = resolve_family_paths(indic, repo_dirs)
    if missing:
        print(f"      WARNING: {len(missing)} families not found in repo: {missing[:10]}…")

    jobs: list[tuple[str, Path]] = []
    for fam in indic:
        name = fam["family"]
        if name not in resolved:
            continue
        fam_dir = args.out / family_slug(name)
        fam_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "family": name,
            "scripts": fam["_scripts"],
            "subsets": fam.get("subsets", []),
            "category": fam.get("category"),
            "axes": fam.get("axes", []),
            "designers": fam.get("designers", []),
            "lastModified": fam.get("lastModified"),
        }
        (fam_dir / "gf_meta.json").write_text(json.dumps(meta, indent=1))
        for path in resolved[name]:
            jobs.append((path, fam_dir / Path(path).name))

    print(f"[3/4] Downloading {len(jobs)} files for {len(resolved)} families…")
    results = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, p, d) for p, d in jobs]
        for fut in tqdm(cf.as_completed(futures), total=len(futures), unit="file"):
            results.append(fut.result())

    failed = [(p, err) for p, ok, err in results if not ok]
    report = {
        "families_selected": len(indic),
        "families_resolved": len(resolved),
        "families_missing_in_repo": missing,
        "files_total": len(jobs),
        "files_failed": failed,
        "script_counts": {},
    }
    for fam in indic:
        for s in fam["_scripts"]:
            report["script_counts"][s] = report["script_counts"].get(s, 0) + 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "download_report.json").write_text(json.dumps(report, indent=1))

    print("[4/4] Done.")
    print(f"      families: {len(resolved)} | files: {len(jobs)} | failed: {len(failed)}")
    print(f"      per-script family counts: {report['script_counts']}")
    if failed:
        print(f"      FAILED sample: {failed[:5]}")


if __name__ == "__main__":
    main()
