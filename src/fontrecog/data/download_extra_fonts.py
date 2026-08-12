"""Phase 1: download non-Google-Fonts Tier A fonts.

Registry-driven. Ships:
  - Lohit family set (Fedora/pagure — NOT on Google Fonts, 10+ Indic scripts)
  - EXTRA_SOURCES registry: SMC/RIT Malayalam, free Urdu Nastaliq, Tamil
    packs, Shobhika, etc. Each entry = archive/file URL(s) + license +
    declared scripts ("auto" = detect from cmap blocks).

Usage:
  python -m fontrecog.data.download_extra_fonts --out data/fonts/extra
  python -m fontrecog.data.download_extra_fonts --only smc_meera rit_rachana
  python -m fontrecog.data.download_extra_fonts --list
"""

from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
import zipfile
from pathlib import Path

import requests
from fontTools.ttLib import TTFont

from fontrecog.data.build_manifest import cmap_script_coverage, name_record
from fontrecog.data.constants import SCRIPT_MIN_CODEPOINTS

LOHIT_URL = "https://releases.pagure.org/lohit/lohit-ttf-20140220.tar.gz"

# URL prefixes for the SALRC/CDAC v2.4 batch (all commit-pinned/immutable).
_SF = "https://downloads.sourceforge.net/project"
_DEB = "https://deb.debian.org/debian/pool/main/f"
_MAATEEN = ("https://raw.githubusercontent.com/maateen/bangla-web-fonts/"
            "71bb1a4f2dca820ab101b32d9374ade913dc0649/fonts")
_EEGARAI = ("https://raw.githubusercontent.com/eegarai/tamil-unicode-fonts/"
            "9f0dcbe0f79c2c9d078454926b0d728e96c9749c")

# Lohit file stem -> (script keys, language label)
LOHIT_SCRIPTS = {
    "Lohit-Assamese": ["bengali"],
    "Lohit-Bengali": ["bengali"],
    "Lohit-Devanagari": ["devanagari"],
    "Lohit-Gujarati": ["gujarati"],
    "Lohit-Kannada": ["kannada"],
    "Lohit-Malayalam": ["malayalam"],
    "Lohit-Marathi": ["devanagari"],
    "Lohit-Nepali": ["devanagari"],
    "Lohit-Odia": ["odia"],
    "Lohit-Oriya": ["odia"],
    "Lohit-Gurmukhi": ["gurmukhi"],
    "Lohit-Punjabi": ["gurmukhi"],
    "Lohit-Tamil": ["tamil"],
    "Lohit-Tamil-Classical": ["tamil"],
    "Lohit-Telugu": ["telugu"],
}


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def download_lohit(out_dir: Path) -> int:
    print(f"Fetching {LOHIT_URL} …")
    resp = requests.get(LOHIT_URL, timeout=180)
    resp.raise_for_status()
    count = 0
    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.name.lower().endswith(".ttf"):
                continue
            stem = Path(member.name).stem
            scripts = LOHIT_SCRIPTS.get(stem)
            if scripts is None:
                continue
            family = stem.replace("-", " ")
            fam_dir = out_dir / slugify(family)
            fam_dir.mkdir(parents=True, exist_ok=True)
            payload = tar.extractfile(member).read()
            (fam_dir / f"{stem}.ttf").write_bytes(payload)
            meta = {
                "family": family,
                "scripts": scripts,
                "subsets": scripts,
                "category": "SANS_SERIF",
                "axes": [],
                "source": "lohit_pagure",
                "license": "OFL",
                "source_page": "https://pagure.io/lohit",
            }
            (fam_dir / "gf_meta.json").write_text(json.dumps(meta, indent=1))
            count += 1
    return count


# --------------------------------------------------------------------------
# Generic registry: archive/file URL(s) -> data/fonts/extra/<family>/ dirs.
# Populated 2026-08-05 for the pre-v2.2 sweep. "scripts": "auto" detects
# scripts from cmap Unicode blocks (mixed-script packs); a list pins them.
# --------------------------------------------------------------------------

EXTRA_SOURCES: dict[str, dict] = {
    # --- SMC Malayalam (gitlab.com/smc + releases.smc.org.in), all OFL ---
    "smc_meera": {
        "files": ["https://gitlab.com/smc/fonts/meera/-/raw/master/ttf/Meera.ttf"],
        "scripts": ["malayalam"], "license": "OFL", "source": "smc",
        "source_page": "https://gitlab.com/smc/fonts/meera",
    },
    "smc_rachana": {
        "files": [
            "https://releases.smc.org.in/fonts/archives/rachana/Version7.0.3/Rachana-Regular.ttf",
            "https://releases.smc.org.in/fonts/archives/rachana/Version7.0.3/Rachana-Bold.ttf",
        ],
        "scripts": ["malayalam"], "license": "OFL", "source": "smc",
        "source_page": "https://gitlab.com/smc/fonts/rachana",
    },
    "smc_meera_tamil": {
        "files": ["https://gitlab.com/smc/fonts/meera-tamil/-/raw/master/ttf/MeeraTamil-Regular.ttf"],
        "scripts": ["tamil"], "license": "OFL", "source": "smc",
        "source_page": "https://gitlab.com/smc/fonts/meera-tamil",
    },
    "smc_dyuthi": {
        "files": ["https://gitlab.com/smc/fonts/dyuthi/-/raw/Version3.0/ttf/Dyuthi.ttf"],
        "scripts": ["malayalam"], "license": "OFL", "source": "smc",
        "source_page": "https://gitlab.com/smc/fonts/dyuthi",
    },
    "smc_malini": {
        "urls": ["https://gitlab.com/api/v4/projects/41015246/packages/generic/fontrelease/v1.000-beta.8/Malini-v1.000-beta.8.zip"],
        "include": r"(?i)\.(ttf|otf)$",
        "scripts": ["malayalam"], "license": "OFL", "source": "smc",
        "source_page": "https://gitlab.com/smc/fonts/Malini",
    },
    "smc_nupuram": {
        "urls": ["https://smc.gitlab.io/fonts/Nupuram/fonts/Nupuram.zip"],
        # static TTFs only; exclude COLR color builds + variable 'VF' builds
        "include": r"(?i)(?<!color)\.ttf$",
        "exclude": r"(?i)(color|\[|vf)",
        "scripts": ["malayalam"], "license": "OFL", "source": "smc",
        "source_page": "https://gitlab.com/smc/fonts/Nupuram",
    },
    # --- Free Urdu Nastaliq/Naskh (perso_arabic). Awami Nastaliq skipped:
    # Graphite-only shaping, HarfBuzz/raqm renders it wrong. ---
    "jameel_noori": {
        "files": ["https://archive.org/download/jameel-noori-nastaleeq/Jameel%20Noori%20Nastaleeq.ttf"],
        "scripts": ["perso_arabic"],
        "license": ("freeware (Jameel/Noori — free use; user approved "
                    "hosting 2026-08-04)"),
        "source": "archive_org_jameel",
        "source_page": "https://archive.org/details/jameel-noori-nastaleeq",
    },
    "mehr_nastaliq": {
        "files": ["https://archive.org/download/mehr-nastaliq-web-1.0-beta/Mehr_Nastaliq_Web_1.0_beta.ttf"],
        "scripts": ["perso_arabic"], "license": "CC BY-SA",
        "source": "archive_org_mehr",
        "source_page": "https://archive.org/details/mehr-nastaliq-web-1.0-beta",
    },
    "sil_scheherazade": {
        "urls": ["https://software.sil.org/downloads/r/scheherazade/ScheherazadeNew-4.500.zip"],
        "include": r"(?i)\.ttf$",
        "scripts": ["perso_arabic"], "license": "OFL", "source": "sil",
        "source_page": "https://software.sil.org/scheherazade/",
    },
    # --- SALRC/CDAC v2.4 batch (2026-08-06). SALRC's own downloads are dead
    # (tdil.mit.gov.in); these are the verified live upstreams for the same
    # fonts. Skipped (no live/clean source): Thoolika, ML-NILA, Jana* series,
    # CDAC ISFOC legacy classics (trans.tdil-dc.gov.in down), UniBangla. ---
    "ekushey_bangla": {
        "files": [
            _SF + "/ekushey/Ekushey%20OpenType%20Bangla%20Fonts/Ekushey%20Durga/Durga_03-09-2005.ttf",
            _SF + "/ekushey/Ekushey%20OpenType%20Bangla%20Fonts/Ekushey%20Punarbhaba/Punarbhaba_27-02-2006.ttf",
            _SF + "/ekushey/Ekushey%20OpenType%20Bangla%20Fonts/Ekushey%20Saraswatii/Saraswatii_03-09-2005.ttf",
            _SF + "/ekushey/Ekushey%20OpenType%20Bangla%20Fonts/Ekushey%20Sharifa/Sharifa_03-09-2005.ttf",
            _SF + "/ekushey/Ekushey%20OpenType%20Bangla%20Fonts/Ekushey%20Sumit/Sumit_03-09-2005.ttf",
            _SF + "/ekushey/Ekushey%20OpenType%20Bangla%20Fonts/Ekushey%20Azad/Azad_27-02-2006.ttf",
            _SF + "/ekushey/Ekushey%20OpenType%20Bangla%20Fonts/Ekushey%20Godhuli/Godhuli_03-09-2005.ttf",
            _SF + "/ekushey/Ekushey%20OpenType%20Bangla%20Fonts/Ekushey%20Mohua/Mohua_07-09-05.ttf",
            _SF + "/ekushey/Ekushey%20OpenType%20Bangla%20Fonts/Ekushey%20Puja/Puja-17-06-2006.ttf",
            _SF + "/ekushey/Ekushey%20OpenType%20Bangla%20Fonts/Rupali/Rupali_01-02-2007.ttf",
        ],
        "scripts": ["bengali"], "license": "GPL (Ekushey project)",
        "source": "ekushey_sf",
        "source_page": "https://sourceforge.net/projects/ekushey/files/Ekushey%20OpenType%20Bangla%20Fonts/",
    },
    "solaimanlipi": {
        "files": [_MAATEEN + "/solaiman-lipi/solaimanlipi-normal-v1.0.ttf",
                  _MAATEEN + "/solaiman-lipi/solaimanlipi-bold-v1.0.ttf",
                  _MAATEEN + "/solaiman-lipi/solaimanlipi-thin-v1.0.ttf"],
        "scripts": ["bengali"], "license": "GPL v2 (Ekushey/SolaimanLipi)",
        "source": "ekushey_solaimanlipi",
        "source_page": "https://github.com/maateen/bangla-web-fonts",
    },
    "mukti": {
        "files": [_MAATEEN + "/mukti/mukti-v3.4.3.ttf",
                  _MAATEEN + "/mukti/muktibold-v3.4.3.ttf",
                  _MAATEEN + "/mukti/muktiita-v3.4.3.ttf",
                  _MAATEEN + "/mukti/muktibi-v3.4.3.ttf"],
        "scripts": ["bengali"], "license": "GPL v2+ (Mukti project)",
        "source": "mukti_project",
        "source_page": "https://github.com/mitradranirban/fonts-mukti",
    },
    "kalpurush": {
        "files": [_MAATEEN + "/kalpurush/Kalpurush-v0.258.ttf"],
        "scripts": ["bengali"], "license": "GPL (Ekushey/Kalpurush)",
        "source": "ekushey_kalpurush",
        "source_page": "https://github.com/maateen/bangla-web-fonts",
    },
    "nikosh": {
        "files": [_MAATEEN + "/nikosh/nikosh-v1.0.ttf"],
        "scripts": ["bengali"],
        "license": "free (Bangladesh Computer Council; same freeware posture "
                   "as Jameel — user approved hosting 2026-08-04)",
        "source": "bcc_nikosh",
        "source_page": "https://github.com/maateen/bangla-web-fonts",
    },
    "siyam_rupali": {
        "files": ["https://raw.githubusercontent.com/potasiyam/Siyam-Rupali/"
                  "f1037dc247439fe5740b8e2f9b0c1afa09b83b9e/Siyamrupali_1_070ship.ttf"],
        "scripts": ["bengali"], "license": "GPL v3",
        "source": "siyam_rupali",
        "source_page": "https://github.com/potasiyam/Siyam-Rupali",
    },
    "beng_extra_debian": {
        "urls": [_DEB + "/fonts-beng-extra/fonts-beng-extra_3.2.1.orig.tar.gz"],
        "include": r"(?i)(JamrulNormal|LikhanNormal)\.ttf$",
        "scripts": ["bengali"], "license": "GPL v2+ (fonts-beng-extra)",
        "source": "debian_beng_extra",
        "source_page": "https://packages.debian.org/sid/fonts-beng-extra",
    },
    "telu_extra_debian": {
        "urls": [_DEB + "/fonts-telu-extra/fonts-telu-extra_2.0.orig.tar.gz"],
        "include": r"(?i)(Pothana2000|vemana2000)\.ttf$",
        "scripts": ["telugu"], "license": "GPL v2+ w/ font exception (K.P. Rao)",
        "source": "debian_telu_extra",
        "source_page": "https://packages.debian.org/sid/fonts-telu-extra",
    },
    "guru_extra_debian": {
        "urls": [_DEB + "/fonts-guru-extra/fonts-guru-extra_2.0.orig.tar.gz"],
        "include": r"(?i)Saab\.ttf$",
        "scripts": ["gurmukhi"], "license": "GPL v2+ (guca/Saab)",
        "source": "debian_guru_extra",
        "source_page": "https://packages.debian.org/sid/fonts-guru-extra",
    },
    "guca_anmoluni": {
        "urls": [_SF + "/guca/AnmolUni%20Font/1.40/anmoluni.1.40.zip"],
        "include": r"(?i)\.ttf$",
        "scripts": ["gurmukhi"], "license": "GPL v2+ (guca/PCRC)",
        "source": "guca_sf",
        "source_page": "https://sourceforge.net/projects/guca/files/AnmolUni%20Font/",
    },
    "orya_extra_debian": {
        "urls": [_DEB + "/fonts-orya-extra/fonts-orya-extra_2.0.orig.tar.gz"],
        "include": r"(?i)utkal\.ttf$",
        "scripts": ["odia"], "license": "GPL (fonts-orya-extra)",
        "source": "debian_orya_extra",
        "source_page": "https://packages.debian.org/sid/fonts-orya-extra",
    },
    "tn_chemmozhi": {
        "files": [_EEGARAI + "/1094_ChemmozhiThendral.ttf",
                  _EEGARAI + "/1094_ChemmozhiThenee.ttf",
                  _EEGARAI + "/1094_ChemmozhiVaigai.ttf"],
        "scripts": ["tamil"],
        "license": "free (Tamil Nadu govt Chemmozhi release)",
        "source": "tn_chemmozhi",
        "source_page": "https://github.com/eegarai/tamil-unicode-fonts",
    },
    # --- v2.4 corpus sweep 2 (2026-08-12) ---
    "ova_olchiki": {
        # Odisha Virtual Academy (govt) free Santali/Ol Chiki pack:
        # Jaherera + Marangburu families, 10 styles. License page states free
        # public distribution; hostable=false until wording is verified.
        # insecure_ok: gov site serves an incomplete TLS chain (missing
        # intermediate); payload is still TTF-validated by fontTools.
        "urls": ["https://tools.ova.gov.in/assets/santali_fonts.zip"],
        "insecure_ok": True,
        "include": r"(?i)\.ttf$",
        "scripts": ["ol_chiki"],
        "license": "free (Odia Virtual Academy, Govt of Odisha)",
        "hostable": False,
        "source": "ova_gov_in",
        "source_page": "https://tools.ova.gov.in/olchiki-fonts-en.html",
    },
    "font_uniol": {
        "urls": ["https://github.com/mitradranirban/font-uniol/releases/download/2.001/UniOl-2.001.zip"],
        "include": r"(?i)\.ttf$",
        "scripts": ["ol_chiki"], "license": "OFL", "source": "font_uniol",
        "source_page": "https://github.com/mitradranirban/font-uniol",
    },
    "lipipra": {
        "files": ["https://raw.githubusercontent.com/abhimm5/Lipipra-font/main/fonts/ttf/lipipragatuchhi-Regular.ttf"],
        "scripts": ["odia"], "license": "OFL", "source": "lipipra",
        "source_page": "https://github.com/abhimm5/Lipipra-font",
    },
}

# RIT — Rachana Institute of Typography (rachana.org.in), all OFL. Distinct
# from the SMC pack (smc_* keys). CI artifact zips per tagged release carry
# fonts/ttf/*.ttf. Display styles (Chingam/Karuna/Keram/Ala/Indira/...) help
# the display-OOD gap; MeeraNew/RIT-Rachana/Sundar are text faces.
_RIT = "https://gitlab.com/rit-fonts/{proj}/-/jobs/artifacts/{tag}/download?job=build-tag"
RIT_PROJECTS = {
    # key suffix -> (gitlab project, release tag, category)
    "ala": ("Ala", "1.0", "DISPLAY"),
    "bahadur": ("Bahadur", "1.0", "DISPLAY"),
    "chingam": ("chingam", "1.2.1", "DISPLAY"),
    "ezhuthu": ("ezhuthu", "1.5.2", "HANDWRITING"),
    "indira": ("Indira", "1.0", "DISPLAY"),
    "karuna": ("karuna", "1.2.2", "DISPLAY"),
    "keram": ("Keram", "1.0", "DISPLAY"),
    "kutty": ("Kutty", "1.3.2", "HANDWRITING"),
    "lasya": ("Lasya", "1.0", "DISPLAY"),
    "lekha": ("Lekha", "1.0", "DISPLAY"),
    "meeranew": ("MeeraNew", "1.6.2", "SANS_SERIF"),
    "panmana": ("Panmana", "1.4.3", "SANS_SERIF"),
    "keraleeyam": ("rit-keraleeyam", "3.2.2", "DISPLAY"),
    "rachana": ("RIT-Rachana", "1.5.2", "SERIF"),
    "unny": ("RIT-Unny", "1.0.1", "DISPLAY"),
    "uroob": ("rit-uroob", "3.0", "SANS_SERIF"),
    "sundar": ("Sundar", "2.3.1", "SANS_SERIF"),
    "thaara": ("Thaara", "1.0", "DISPLAY"),
    "tnjoy": ("tnjoy", "1.6.2", "SERIF"),
}
for _k, (_proj, _tag, _cat) in RIT_PROJECTS.items():
    EXTRA_SOURCES[f"rit_{_k}"] = {
        "urls": [_RIT.format(proj=_proj, tag=_tag)],
        "include": r"(?i)ttf/.*\.ttf$",
        "exclude": r"(?i)(\[|vf|variable)",
        "scripts": ["malayalam"], "license": "OFL", "source": "rit",
        "category": _cat,
        "source_page": f"https://gitlab.com/rit-fonts/{_proj}",
    }
# RIT Unny is a Latin-only display face (0 Malayalam cps) despite the
# collection focus; let cmap detection assign its script.
EXTRA_SOURCES["rit_unny"]["scripts"] = "auto"

# archive.org hindi-all-in-one-fonts / Hindi-Fonts-Unicode.zip — mixed-license
# Unicode Devanagari pack. Per-file curation (2026-08-05): GF families in the
# zip are skipped at runtime (already in corpus); "Ek Mukta" skipped = Mukta's
# pre-GF name (same design, would alias a trained class). Microsoft fonts are
# trained for recognition but hostable=false (no WOFF2 redistribution).
HINDI_UNICODE_ZIP = ("https://archive.org/download/hindi-all-in-one-fonts/"
                     "HINDI%20FONTS%20GOOGLE%20KEYBOARDS/Hindi-Fonts-Unicode.zip")
HINDI_UNICODE_MD5 = "c879d660b310210283c3934139a57608"
_MS_PROPRIETARY = ("proprietary (Microsoft Windows system font; trained for "
                   "recognition only, never redistributed — hostable=false)")
_CDAC_FREE = ("C-DAC/TDIL free download (free for non-commercial use; "
              "user approved hosting 2026-08-04)")
_GPL_LIBRE = "GPL/libre (indlinux/community release)"

# basename -> (license, hostable, source tag); families not listed here and
# not already in the manifest are skipped (safe default for curated pack).
HINDI_UNICODE_FILES: dict[str, tuple[str, bool, str]] = {
    "Akshar_Unicode.ttf": (_GPL_LIBRE, True, "akshar_unicode"),
    "Chandas.ttf": ("GPL+FE (Sanskrit-web/MihailJP)", True, "chandas"),
    "GIST-BRXOTVinit.ttf": (_CDAC_FREE, True, "cdac_gist"),
    "GIST-DGROTDhruv.ttf": (_CDAC_FREE, True, "cdac_gist"),
    "GIST-DVOTKishor.TTF": (_CDAC_FREE, True, "cdac_gist"),
    "GIST-DVOTMohini.ttf": (_CDAC_FREE, True, "cdac_gist"),
    "Gargi.ttf": (_GPL_LIBRE, True, "indlinux"),
    "Aparajita.ttf": (_MS_PROPRIETARY, False, "microsoft"),
    "MANGAL.TTF": (_MS_PROPRIETARY, False, "microsoft"),
    "Samyak-Devanagari.ttf": (_GPL_LIBRE, True, "samyak"),
    "Sarai.ttf": (_GPL_LIBRE, True, "indlinux"),
    "kalimati.ttf": (_GPL_LIBRE, True, "kalimati"),
    "samanata.ttf": (_GPL_LIBRE, True, "indlinux"),
    "Kokila.ttf": (_MS_PROPRIETARY, False, "microsoft"),
    "Nakula.ttf": ("GPL w/ font exception (IITS)", True, "nakula_sahadeva"),
    "Nirmala.ttf": (_MS_PROPRIETARY, False, "microsoft"),
    "Sahadeva.ttf": ("GPL w/ font exception (IITS)", True, "nakula_sahadeva"),
    "SakalBharati Normal.ttf": (_CDAC_FREE, True, "cdac_sakal_bharati"),
    "Sanskrit2003.ttf": ("free (Omkarananda Ashram)", True, "sanskrit2003"),
    "Sanskrit_text.ttf": (_MS_PROPRIETARY, False, "microsoft"),
    "Siddhanta.ttf": ("free for personal use (M. Bayaryn — user approved hosting 2026-08-04)", True, "siddhanta"),
    "utsaah.ttf": (_MS_PROPRIETARY, False, "microsoft"),
}


def ingest_hindi_unicode_pack(out_dir: Path, existing_families: set[str],
                              zip_path: Path | None = None) -> int:
    payload = Path(zip_path).read_bytes() if zip_path else _fetch([HINDI_UNICODE_ZIP])
    import hashlib
    digest = hashlib.md5(payload).hexdigest()
    if digest != HINDI_UNICODE_MD5:
        raise RuntimeError(f"Hindi-Fonts-Unicode.zip MD5 mismatch: {digest}")
    count = 0
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for info in zf.infolist():
            base = Path(info.filename).name
            entry = HINDI_UNICODE_FILES.get(base)
            if entry is None:
                continue
            license_str, hostable, source = entry
            data = zf.read(info)
            font = TTFont(io.BytesIO(data), lazy=True, fontNumber=0)
            family = (name_record(font, 16, 1) or Path(base).stem).strip()
            font.close()
            if family in existing_families:
                print(f"    skip {base}: family {family!r} already in corpus")
                continue
            scripts = detect_scripts(data)
            if not scripts:
                print(f"    skip {base}: no script coverage")
                continue
            fam_dir = out_dir / slugify(family)
            fam_dir.mkdir(parents=True, exist_ok=True)
            (fam_dir / base).write_bytes(data)
            (fam_dir / "gf_meta.json").write_text(json.dumps({
                "family": family, "scripts": scripts, "subsets": scripts,
                "category": "SANS_SERIF", "axes": [], "source": source,
                "license": license_str, "hostable": hostable,
                "source_page": "https://archive.org/details/hindi-all-in-one-fonts",
            }, indent=1))
            count += 1
            print(f"    + {family:24s} scripts={','.join(scripts)} hostable={hostable}")
    return count

UA = {"User-Agent": "Mozilla/5.0 (fontrecog corpus builder)"}
# SourceForge serves an HTML mirror-picker to browser UAs but the raw file
# to CLI ones.
UA_CLI = {"User-Agent": "curl/8.6.0"}


def _fetch(urls: list[str], insecure_ok: bool = False) -> bytes:
    last: Exception | None = None
    for url in urls:
        headers = UA_CLI if "sourceforge.net" in url else UA
        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=300, headers=headers,
                                    verify=not insecure_ok)
                resp.raise_for_status()
                if len(resp.content) < 1024:
                    raise ValueError(f"suspiciously small payload ({len(resp.content)}B)")
                return resp.content
            except Exception as exc:  # noqa: BLE001
                last = exc
                print(f"    fetch attempt {attempt + 1} failed for {url}: {exc}")
    raise RuntimeError(f"all mirrors failed: {last}")


def _iter_archive_fonts(payload: bytes, url: str, include: str | None,
                        exclude: str | None = None):
    """Yield (filename, bytes) for font members of a zip/tar.gz/plain file."""
    pat = re.compile(include) if include else None
    neg = re.compile(exclude) if exclude else None

    def want(name: str) -> bool:
        base = Path(name).name
        if base.startswith("._") or "__MACOSX" in name:
            return False
        if not base.lower().endswith((".ttf", ".otf")):
            return False
        if neg and neg.search(name):
            return False
        return pat.search(name) is not None if pat else True

    if url.lower().endswith((".ttf", ".otf")):
        yield Path(url.split("?")[0]).name, payload
        return
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            for info in zf.infolist():
                if not info.is_dir() and want(info.filename):
                    yield Path(info.filename).name, zf.read(info)
        return
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as tar:
        for member in tar.getmembers():
            if member.isfile() and want(member.name):
                yield Path(member.name).name, tar.extractfile(member).read()


def detect_scripts(payload: bytes) -> list[str]:
    font = TTFont(io.BytesIO(payload), lazy=True, fontNumber=0)
    try:
        cps = set(font.getBestCmap().keys())
    except Exception:
        cps = set()
    finally:
        font.close()
    cov = cmap_script_coverage(cps)
    return sorted(s for s, n in cov.items() if n >= SCRIPT_MIN_CODEPOINTS[s])


def ingest_source(key: str, src: dict, out_dir: Path) -> int:
    print(f"[{key}] fetching …")
    pairs = []
    if "files" in src:
        for url in src["files"]:
            payload = _fetch([url], src.get("insecure_ok", False))
            pairs.extend(_iter_archive_fonts(payload, url, None))
    else:
        payload = _fetch(src["urls"], src.get("insecure_ok", False))
        pairs = list(_iter_archive_fonts(payload, src["urls"][0],
                                         src.get("include"), src.get("exclude")))
    count = 0
    # drop .otf when a byte-different .ttf twin of the same stem exists
    stems_with_ttf = {Path(f).stem.lower() for f, _ in pairs if f.lower().endswith(".ttf")}
    pairs = [(f, d) for f, d in pairs
             if f.lower().endswith(".ttf") or Path(f).stem.lower() not in stems_with_ttf]
    seen: dict[str, str] = {}
    for fname, data in pairs:
        font = TTFont(io.BytesIO(data), lazy=True, fontNumber=0)
        family = src.get("family") or name_record(font, 16, 1) or Path(fname).stem
        if not slugify(family):  # non-Latin name record (e.g. Malayalam); fall back
            family = name_record(font, 1) or Path(fname).stem
        font.close()
        scripts = src["scripts"]
        if scripts == "auto":
            scripts = detect_scripts(data)
            if not scripts:
                print(f"    skip {fname}: no script coverage detected")
                continue
        fam_dir = out_dir / slugify(family)
        fam_dir.mkdir(parents=True, exist_ok=True)
        dest = fam_dir / fname
        if dest.exists() and dest.read_bytes() == data:
            pass  # idempotent re-run
        else:
            dest.write_bytes(data)
        prev = seen.get(slugify(family))
        merged_scripts = sorted(set(scripts) | set(json.loads(prev).get("scripts", []))) if prev else list(scripts)
        meta = {
            "family": family,
            "scripts": merged_scripts,
            "subsets": merged_scripts,
            "category": src.get("category", "SANS_SERIF"),
            "axes": [],
            "source": src.get("source", key),
            "license": src["license"],
            "hostable": src.get("hostable", True),
            "source_page": src.get("source_page") or (src.get("urls") or src["files"])[0],
        }
        (fam_dir / "gf_meta.json").write_text(json.dumps(meta, indent=1))
        seen[slugify(family)] = json.dumps(meta)
        count += 1
    if count == 0:
        raise RuntimeError("no font files matched in payload")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/fonts/extra"))
    parser.add_argument("--only", nargs="+", help="registry keys to ingest (default: all)")
    parser.add_argument("--list", action="store_true", help="list registry entries and exit")
    parser.add_argument("--skip-lohit", action="store_true")
    args = parser.parse_args()

    if args.list:
        for key, src in EXTRA_SOURCES.items():
            first = (src.get("urls") or src.get("files"))[0]
            print(f"{key:24s} {src.get('license','?'):12s} {first}")
        return

    args.out.mkdir(parents=True, exist_ok=True)

    if args.only is None and not args.skip_lohit:
        try:
            n = download_lohit(args.out)
            print(f"Lohit: {n} font files ingested")
        except Exception as exc:
            print(f"Lohit source failed (non-fatal, retry later): {exc}")

    keys = args.only if args.only else list(EXTRA_SOURCES)
    total = ok = 0
    for key in keys:
        if key not in EXTRA_SOURCES:
            print(f"!! unknown registry key: {key}")
            continue
        total += 1
        try:
            n = ingest_source(key, EXTRA_SOURCES[key], args.out)
            print(f"{key}: {n} font files ingested")
            ok += 1
        except Exception as exc:
            print(f"!! {key} FAILED: {exc}")
    print(f"registry: {ok}/{total} sources ok")


if __name__ == "__main__":
    main()
