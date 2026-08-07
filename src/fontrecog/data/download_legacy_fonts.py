"""Tier C: ingest legacy (non-Unicode) freeware DTP fonts.

v1 registry: the KrutiDev family (38 numbered styles, shared krutidev010
encoding) from a public GitHub mirror. Each numbered style is its own visual
design (bold/condensed/ornamental variants of the Remington-era standard),
so each becomes its own class family.

v2.1 addition: the DevLys family (Internet Archive mirror, 77 TTFs covering
DevLys 010–260 incl. Condensed/Thin/Wide designs). Same krutidev010
encoding (verified byte-identical converter tables). DevLys OS/2 metadata
lies — Bold/Italic files declare usWeightClass 400 and upright — so weight
and italic bits are repaired from the name-table subfamily at ingest.

Files land in data/fonts/legacy/<slug>/ with gf_meta.json carrying
`encoding` so the manifest and renderer route them around HarfBuzz.

Usage:
  python -m fontrecog.data.download_legacy_fonts
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import requests

from fontrecog.data.constants import HTTP_USER_AGENT

OUT_DIR = Path("data/fonts/legacy")

KRUTIDEV_REPO = "Narenbairagi11/krutidev"
KRUTIDEV_TREE = f"https://api.github.com/repos/{KRUTIDEV_REPO}/git/trees/main?recursive=1"
KRUTIDEV_RAW = f"https://raw.githubusercontent.com/{KRUTIDEV_REPO}/main/"


def ingest_krutidev(session: requests.Session) -> int:
    resp = session.get(KRUTIDEV_TREE, timeout=30)
    resp.raise_for_status()
    files = [
        t["path"] for t in resp.json()["tree"]
        if t["type"] == "blob" and t["path"].lower().endswith((".ttf", ".otf"))
    ]
    count = 0
    for path in sorted(files):
        num = path.split("-")[1].split(".")[0]  # KrutiDev-010.ttf -> 010
        family = f"Kruti Dev {num}"
        slug = f"krutidev{num}"
        fam_dir = OUT_DIR / slug
        fam_dir.mkdir(parents=True, exist_ok=True)
        dest = fam_dir / f"KrutiDev-{num}.ttf"
        if not dest.exists():
            blob = session.get(KRUTIDEV_RAW + path, timeout=60)
            blob.raise_for_status()
            dest.write_bytes(blob.content)
        (fam_dir / "gf_meta.json").write_text(json.dumps({
            "family": family,
            "scripts": ["devanagari"],
            "subsets": ["devanagari"],
            "category": "LEGACY_DTP",
            "encoding": "krutidev010",
            "source": "github_narenbairagi_krutidev",
            "license": "freeware (legacy DTP, no explicit license)",
            "source_page": f"https://github.com/{KRUTIDEV_REPO}",
        }, ensure_ascii=False, indent=1))
        count += 1
    return count


DEVLYS_ZIP = ("https://archive.org/download/hindi-all-in-one-fonts/"
              "HINDI%20FONTS%20GOOGLE%20KEYBOARDS/Devlys-fonts.zip")
DEVLYS_ZIP_MD5 = "2827a05628cef5314802fd84d320126f"
DEVLYS_PAGE = "https://archive.org/details/hindi-all-in-one-fonts"
DEVLYS_LICENSE = ("free download (legacy DTP; 'free for personal use' per "
                  "aggregators, attributed Sanjay Tiwari; no OFL grant; "
                  "25+ yrs open circulation — user approved 2026-08-04)")

_SUBFAMILY_WEIGHT = {
    "thin": 100, "extralight": 200, "ultralight": 200, "light": 300,
    "medium": 500, "semibold": 600, "demibold": 600,
    "bold": 700, "bold italic": 700, "extrabold": 800, "ultrabold": 800,
    "black": 900, "heavy": 900,
}


def repair_devlys_metadata(blob: bytes, dest: Path) -> tuple[str, str]:
    """Fix lying OS/2/head/post bits from the name-table subfamily.

    Legacy DTP packs (DevLys, Kruti Dev archive) routinely declare
    usWeightClass 400 and upright even for Bold/Italic/Thin cuts; the
    name-table subfamily is the only truth. Downstream (manifest weight
    labels, WOFF2 slugs, API weight output) trusts these tables.
    Returns (family, subfamily) from the name table.
    """
    from fontTools.ttLib import TTFont

    font = TTFont(io.BytesIO(blob))
    name = font["name"]
    family = str(name.getDebugName(16) or name.getDebugName(1) or "").strip()
    subfamily = str(name.getDebugName(17) or name.getDebugName(2) or "").strip()
    sub = subfamily.lower()

    sub_key = sub.replace("italic", "").strip() or sub
    weight = _SUBFAMILY_WEIGHT.get(sub) or _SUBFAMILY_WEIGHT.get(sub_key)
    if weight is None:
        declared = int(font["OS/2"].usWeightClass or 400)
        weight = declared if 100 <= declared <= 900 else 400
    italic = "italic" in sub
    font["OS/2"].usWeightClass = weight
    if italic:
        font["OS/2"].fsSelection |= 0x01
        font["OS/2"].fsSelection &= ~0x40  # clear REGULAR
        font["head"].macStyle |= 0x02
        if "post" in font and not float(font["post"].italicAngle or 0):
            font["post"].italicAngle = -10.0
    if weight == 700:
        font["OS/2"].fsSelection |= 0x20
        font["head"].macStyle |= 0x01
    font.save(dest)
    return family, subfamily


def ingest_devlys(session: requests.Session,
                  zip_path: Path | None = None) -> int:
    if zip_path is not None:
        content = Path(zip_path).read_bytes()
    else:
        content = None
        for attempt in range(4):  # archive.org nodes flake intermittently
            try:
                resp = session.get(DEVLYS_ZIP, timeout=180)
                resp.raise_for_status()
                content = resp.content
                break
            except requests.RequestException as exc:
                print(f"  devlys zip attempt {attempt + 1}: {exc}")
        if content is None:
            raise SystemExit("Devlys-fonts.zip download failed")
    digest = hashlib.md5(content).hexdigest()
    if digest != DEVLYS_ZIP_MD5:
        raise SystemExit(f"Devlys-fonts.zip MD5 mismatch: {digest}")

    count = 0
    zf = zipfile.ZipFile(io.BytesIO(content))
    families: dict[str, list[str]] = {}
    for info in sorted(zf.infolist(), key=lambda i: i.filename):
        if not info.filename.lower().endswith((".ttf", ".otf")):
            continue
        blob = zf.read(info)
        # normalize e.g. "DevLys-050-Condensed (3).ttf" / "Devlys-010.ttf"
        clean = re.sub(r"\s*\(\d+\)", "", Path(info.filename).name)
        clean = re.sub(r"^devlys", "DevLys", clean, flags=re.I)
        tmp = OUT_DIR / "_devlys_tmp.ttf"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        family, _ = repair_devlys_metadata(blob, tmp)
        family = re.sub(r"^devlys", "DevLys", family, flags=re.I)
        slug = re.sub(r"[^a-z0-9]+", "", family.lower())
        fam_dir = OUT_DIR / slug
        fam_dir.mkdir(parents=True, exist_ok=True)
        tmp.rename(fam_dir / clean)
        families.setdefault(slug, []).append(family)
        count += 1
    tmp_left = OUT_DIR / "_devlys_tmp.ttf"
    if tmp_left.exists():
        tmp_left.unlink()

    for slug, fams in families.items():
        (OUT_DIR / slug / "gf_meta.json").write_text(json.dumps({
            "family": fams[0],
            "scripts": ["devanagari"],
            "subsets": ["devanagari"],
            "category": "LEGACY_DTP",
            "encoding": "krutidev010",
            "source": "archive_org_hindi_all_in_one",
            "license": DEVLYS_LICENSE,
            "source_page": DEVLYS_PAGE,
        }, ensure_ascii=False, indent=1))
    print(f"DevLys: {count} files -> {len(families)} family dirs")
    return count


KRUTIDEV_FULL_ZIP = ("https://archive.org/download/hindi-all-in-one-fonts/"
                     "HINDI%20FONTS%20GOOGLE%20KEYBOARDS/Kruti-Dev-Fonts.zip")
KRUTIDEV_FULL_MD5 = "06850eab58f120f216b7ff7b26382745"
KRUTIDEV_LICENSE = ("free download (legacy DTP; freeware per aggregators; "
                    "no OFL grant; 25+ yrs open circulation — user approved "
                    "hosting 2026-08-04)")


def ingest_krutidev_full(session: requests.Session,
                         zip_path: Path | None = None) -> int:
    """Full archive.org Kruti Dev pack (270 files, ~268 families).

    Skips families already ingested (GitHub-38 / earlier runs) so file
    versions never mix within a family dir; dedupes byte-identical
    members; repairs lying OS/2 metadata like DevLys (KRDEV040-BOLD
    declares w400 sub=' Bold'; KRDEV40 declares Thin w100 — kept).
    """
    if zip_path is not None:
        content = Path(zip_path).read_bytes()
    else:
        content = None
        for attempt in range(4):
            try:
                resp = session.get(KRUTIDEV_FULL_ZIP, timeout=300)
                resp.raise_for_status()
                content = resp.content
                break
            except requests.RequestException as exc:
                print(f"  krutidev full zip attempt {attempt + 1}: {exc}")
        if content is None:
            raise SystemExit("Kruti-Dev-Fonts.zip download failed")
    digest = hashlib.md5(content).hexdigest()
    if digest != KRUTIDEV_FULL_MD5:
        raise SystemExit(f"Kruti-Dev-Fonts.zip MD5 mismatch: {digest}")

    existing = {d.name for d in OUT_DIR.iterdir() if d.is_dir()} if OUT_DIR.exists() else set()
    count = skipped_existing = 0
    seen_md5: set[str] = set()
    families: dict[str, str] = {}
    zf = zipfile.ZipFile(io.BytesIO(content))
    for info in sorted(zf.infolist(), key=lambda i: i.filename):
        base = Path(info.filename).name
        if not base.lower().endswith((".ttf", ".otf")) or "__MACOSX" in info.filename:
            continue
        blob = zf.read(info)
        file_md5 = hashlib.md5(blob).hexdigest()
        if file_md5 in seen_md5:
            continue
        seen_md5.add(file_md5)
        tmp = OUT_DIR / "_krutidev_tmp.ttf"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        family, _ = repair_devlys_metadata(blob, tmp)
        slug = re.sub(r"[^a-z0-9]+", "", family.lower())
        if slug in existing and slug not in families:
            skipped_existing += 1
            tmp.unlink()
            continue
        fam_dir = OUT_DIR / slug
        fam_dir.mkdir(parents=True, exist_ok=True)
        clean = re.sub(r"\s*\(\d+\)", "", base)
        tmp.rename(fam_dir / clean)
        families.setdefault(slug, family)
        count += 1
    tmp_left = OUT_DIR / "_krutidev_tmp.ttf"
    if tmp_left.exists():
        tmp_left.unlink()

    for slug, family in families.items():
        (OUT_DIR / slug / "gf_meta.json").write_text(json.dumps({
            "family": family,
            "scripts": ["devanagari"],
            "subsets": ["devanagari"],
            "category": "LEGACY_DTP",
            "encoding": "krutidev010",
            "source": "archive_org_hindi_all_in_one",
            "license": KRUTIDEV_LICENSE,
            "source_page": DEVLYS_PAGE,
        }, ensure_ascii=False, indent=1))
    print(f"KrutiDev full pack: {count} files -> {len(families)} new family dirs "
          f"({skipped_existing} files skipped, family already ingested)")
    return count


def main() -> None:
    session = requests.Session()
    session.headers["User-Agent"] = HTTP_USER_AGENT
    n = ingest_krutidev(session)
    print(f"KrutiDev: {n} font files ingested -> {OUT_DIR}")
    n = ingest_devlys(session)
    print(f"DevLys: {n} font files ingested -> {OUT_DIR}")
    n = ingest_krutidev_full(session)
    print(f"KrutiDev full pack: {n} font files ingested -> {OUT_DIR}")


if __name__ == "__main__":
    main()
