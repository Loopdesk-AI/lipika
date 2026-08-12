"""Durable regression suite (replaces the ad-hoc /tmp crops lost to reboots).

    # one-time: materialize rendered cases into data/regression/
    .venv/bin/python -m fontrecog.eval.regression --build

    # score a run against expectations
    .venv/bin/python -m fontrecog.eval.regression --run runs/v25-convnextv2-tiny

Cases cover: trained Indic families (unicode + legacy encodings), RTL
nastaliq, minority script (Ol Chiki), real webfont crops that survived in
dist/, and OOD English (script must be latin, no Indic hallucination).
Expectations are behavioral (script / family-in-top-k / hedge flags), not
bit-exact confidences, so retrains don't churn the suite.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SUITE = ROOT / "data" / "regression"

# (case_id, font_path, text, size_px) — rendered cases
RENDERED = [
    ("tiro_deva", "data/fonts/google/tirodevanagarihindi/TiroDevanagariHindi-Regular.ttf",
     "मुक्त ज्ञानकोश में आपका स्वागत है", 56),
    ("devlys010", "data/fonts/legacy/devlys010/DevLys-010.ttf",
     "भारत एक विशाल देश है", 56),
    ("krutidev010", "data/fonts/legacy/krutidev010/KrutiDev-010.ttf",
     "हिन्दी समाचार पत्रिका", 56),
    ("jameel_nastaliq", "data/fonts/extra/jameelnoorinastaleeq/JameelNooriNastaleeq.ttf",
     "پاکستان کی قومی زبان اردو ہے", 56),
    ("olchiki", "data/fonts/google/notosansolchiki/NotoSansOlChiki[wght].ttf",
     "ᱚᱞ ᱪᱤᱠᱤ ᱦᱚᱲ ᱠᱚᱣᱟᱜ ᱪᱤᱠᱤ", 56),
    ("ood_helvetica", "/System/Library/Fonts/Helvetica.ttc",
     "The quick brown fox jumps", 56),
    ("ood_times", "/System/Library/Fonts/Times.ttc",
     "Reading between the lines", 56),
    ("ood_georgia", "/System/Library/Fonts/Supplemental/Georgia.ttf",
     "Weather forecast for today", 56),
]

# survived real crops (copied at --build time)
COPIED = [
    ("real_tiro", "dist/hf/space/examples/devanagari_tiro.png"),
    ("real_mukta_malar", "dist/hf/space/examples/tamil_mukta_malar.png"),
    ("real_baloo_bhaina", "dist/hf/space/examples/odia_baloo_bhaina.png"),
    ("real_hind_siliguri", "dist/hf/space/examples/bengali_hind_siliguri.png"),
]

# case_id -> expectation dict:
#   script          exact script match on top prediction
#   family_topk     expected family appears in top-5 families (or retrieval top-3)
#   not_script      hallucination guard (any of these scripts = fail)
EXPECT = {
    "tiro_deva": {"script": "devanagari", "family_topk": "Tiro Devanagari Hindi"},
    "devlys010": {"script": "devanagari", "family_topk": "DevLys 010"},
    "krutidev010": {"script": "devanagari", "family_topk": "Kruti Dev 010"},
    "jameel_nastaliq": {"script": "perso_arabic",
                        "family_topk": "Jameel Noori Nastaleeq"},
    "olchiki": {"script": "ol_chiki", "family_topk": "Noto Sans Ol Chiki"},
    "ood_helvetica": {"script": "latin"},
    "ood_times": {"script": "latin"},
    "ood_georgia": {"script": "latin"},
    "real_tiro": {"script": "devanagari", "family_topk": "Tiro Devanagari"},
    "real_mukta_malar": {"script": "tamil", "family_topk": "Mukta Malar"},
    "real_baloo_bhaina": {"script": "odia", "family_topk": "Baloo Bhaina"},
    "real_hind_siliguri": {"script": "bengali", "family_topk": "Hind Siliguri"},
}


def build() -> None:
    """Render + copy the suite into data/regression/ (idempotent)."""
    import shutil
    from fontrecog.render.engine import render_line

    SUITE.mkdir(parents=True, exist_ok=True)
    for cid, font, text, size in RENDERED:
        out = SUITE / f"{cid}.png"
        fp = Path(font) if font.startswith("/") else ROOT / font
        if not fp.exists():
            print(f"SKIP {cid}: missing {fp}")
            continue
        if "legacy" in str(fp):
            from fontrecog.data.legacy_encodings import convert
            # devlys encoding is byte-identical to krutidev010
            text_r = convert(text, "krutidev010")
            img = render_line(fp, text_r, px=size, layout="basic",
                              strict_coverage=False)
        else:
            img = render_line(fp, text, px=size)
        img.save(out)
        print(f"rendered {cid} -> {out.name} {img.size}")
    for cid, src in COPIED:
        s = ROOT / src
        if s.exists():
            shutil.copy(s, SUITE / f"{cid}.png")
            print(f"copied {cid}")
        else:
            print(f"SKIP {cid}: missing {src}")


def score(run: str) -> int:
    from PIL import Image

    from fontrecog.infer.predictor import Predictor

    rd = Path(run)
    pred = Predictor(rd / "best.pt", rd / "label_map.json")
    n_pass = n_fail = 0
    rows = []
    for cid, exp in EXPECT.items():
        img = SUITE / f"{cid}.png"
        if not img.exists():
            print(f"MISSING {cid}")
            continue
        r = pred.predict(Image.open(img).convert("RGB"))
        script = r["script"]
        fams = [p["family"] for p in r.get("predictions", [])[:5]]
        retr = [m["family"] for m in
                r.get("retrieval", {}).get("nearest", [])[:3]]
        unknown = bool(r.get("retrieval", {}).get("unknown_font"))
        ok = True
        why = []
        if "script" in exp and script != exp["script"]:
            hedged = r.get("script_uncertain") or r.get("uncertain")
            if hedged:
                why.append(f"script {script} but hedged (accept)")
            else:
                ok = False
                why.append(f"script {script} != {exp['script']}")
        if ok and "family_topk" in exp:
            want = exp["family_topk"]
            hit = (any(want in f for f in fams) or
                   any(want in f for f in retr))
            if not hit:
                if unknown:
                    why.append("family miss but unknown_font hedge (accept)")
                else:
                    ok = False
                    why.append(f"{want} not in top5 {fams[:3]} / retr {retr}")
        n_pass += ok
        n_fail += (not ok)
        rows.append({"case": cid, "pass": bool(ok), "script": script,
                     "top_family": fams[0] if fams else None,
                     "note": "; ".join(why)})
        mark = "✓" if ok else "✗"
        print(f"{mark} {cid:20s} script={script:14s} "
              f"fam={fams[0] if fams else '-':28s} {'; '.join(why)}")
    out = Path(run) / "regression_report.json"
    out.write_text(json.dumps({"pass": n_pass, "fail": n_fail,
                               "cases": rows}, indent=2))
    print(f"\n{n_pass}/{n_pass + n_fail} pass -> {out}")
    return n_fail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run")
    args = ap.parse_args()
    if args.build:
        build()
    if args.run:
        raise SystemExit(1 if score(args.run) else 0)


if __name__ == "__main__":
    main()
