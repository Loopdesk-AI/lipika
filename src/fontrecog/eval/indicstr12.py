"""IndicSTR12 real scene-text eval (plan.md §5.2 lever 2).

27.6k real word crops (IIIT-H, ICDAR 2023) across 12 Indian languages —
wall paintings, signboards, banners; no font ground truth. What it measures:

  script-ID  — language → script is known, so script top-1 on real ink is a
               hard metric (the R1 harness only covers fonts we can render).
  hedging    — crops are overwhelmingly non-corpus fonts (hand-painted,
               commercial vinyl cuts): `unknown_font` should fire often and
               high-confidence family claims should be rare. Tracked as
               distributions, not pass/fail — some crops ARE corpus fonts
               (Noto/Lohit signage prints).

Data stays local (data/real_indicstr12/, gitignored) — crawled Google
Images content, research use, never redistributed (same stance as R1/R3).

    .venv/bin/python -m fontrecog.eval.indicstr12 prep
    .venv/bin/python -m fontrecog.eval.indicstr12 score --per-lang 150
    .venv/bin/python -m fontrecog.eval.indicstr12 report
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("data/real_indicstr12")
CROPS = ROOT / "verified_twice"
LABELS = ROOT / "labels.csv"
REPORT = ROOT / "indicstr12_report.json"

LANG_SCRIPT = {
    "assamese": "bengali",
    "bengali": "bengali",
    "gujarati": "gujarati",
    "hindi": "devanagari",
    "kannada": "kannada",
    "malayalam": "malayalam",
    "marathi": "devanagari",
    "odia": "odia",
    "punjabi": "gurmukhi",
    "tamil": "tamil",
    "telugu": "telugu",
    "urdu": "perso_arabic",
}


def prep() -> None:
    # Word-level crops live in <lang>/cropped_images/ with a single
    # word_image_gt.txt (filename \t transcription). Scene images at the
    # lang root are full signboards — wrong unit for font ID.
    rows = []
    for lang_dir in sorted(CROPS.iterdir()):
        if not lang_dir.is_dir() or lang_dir.name not in LANG_SCRIPT:
            continue
        script = LANG_SCRIPT[lang_dir.name]
        crop_dir = lang_dir / "cropped_images"
        gt_file = crop_dir / "word_image_gt.txt"
        texts = {}
        if gt_file.exists():
            for line in gt_file.read_text().splitlines():
                name, _, text = line.partition("\t")
                texts[name.strip()] = text.strip()
        for img in sorted(crop_dir.glob("*.jpeg")):
            rows.append({"image": str(img.relative_to(ROOT)),
                         "language": lang_dir.name, "script": script,
                         "text": texts.get(img.name, "")})
    with open(LABELS, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "language", "script", "text"])
        w.writeheader()
        w.writerows(rows)
    by_lang = Counter(r["language"] for r in rows)
    print(f"{len(rows)} crops -> {LABELS}")
    for lang, n in sorted(by_lang.items()):
        print(f"  {lang:<10} {n:>6}  ({LANG_SCRIPT[lang]})")


def prep_train(min_h: int = 14) -> None:
    """Materialize script-only TRAINING crops (family="" -> family_idx -1).

    224² letterboxed JPEGs + labels.csv in the real_train schema, consumed
    via SynthDataset real_root="data/real_train,data/real_indicstr12/train".
    Crops scored by the eval harness (scores.csv) are excluded so the
    benchmark stays untouched; sub-min_h crops are dropped as noise.
    """
    from PIL import Image

    scored = set()
    if (ROOT / "scores.csv").exists():
        with open(ROOT / "scores.csv") as fh:
            scored = {r["image"] for r in csv.DictReader(fh)}
    out = ROOT / "train"
    (out / "images").mkdir(parents=True, exist_ok=True)
    with open(LABELS) as fh:
        rows = list(csv.DictReader(fh))
    kept, out_rows = 0, []
    for r in rows:
        if r["image"] in scored:
            continue
        src = ROOT / r["image"]
        try:
            img = Image.open(src).convert("RGB")
        except Exception:
            continue
        w, h = img.size
        if h < min_h or w * h < 1200:
            continue
        side = max(w, h)
        canvas = Image.new("RGB", (side, side),
                           img.getpixel((0, 0)))
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        canvas = canvas.resize((224, 224), Image.BICUBIC)
        name = f"{r['language']}_{Path(r['image']).name}"
        canvas.save(out / "images" / name, "JPEG", quality=92)
        out_rows.append({"image": name, "family": "", "script": r["script"],
                         "weight": "", "width": "", "italic": ""})
        kept += 1
    with open(out / "labels.csv", "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["image", "family", "script",
                                            "weight", "width", "italic"])
        w_.writeheader()
        w_.writerows(out_rows)
    by_script = Counter(r["script"] for r in out_rows)
    print(f"{kept} training crops -> {out} (excluded {len(scored)} eval, "
          f"dropped {len(rows) - len(scored) - kept} tiny/broken)")
    for s, n in sorted(by_script.items()):
        print(f"  {s:<14} {n:>6}")


def score(per_lang: int, seed: int, repo: str, run: str | None = None) -> None:
    from PIL import Image

    from fontrecog.infer.predictor import Predictor

    with open(LABELS) as fh:
        rows = list(csv.DictReader(fh))
    rng = random.Random(seed)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_lang[r["language"]].append(r)
    sample = []
    for lang, rs in sorted(by_lang.items()):
        sample += rng.sample(rs, min(per_lang, len(rs)))

    if run:
        from pathlib import Path as _P
        rd = _P(run)
        pred = Predictor(rd / "best.pt", rd / "label_map.json")
    else:
        pred = Predictor.from_pretrained(repo)
    out_rows = []
    for i, r in enumerate(sample):
        try:
            img = Image.open(ROOT / r["image"]).convert("RGB")
            resp = pred.predict(img, top_k=3)
        except Exception as exc:  # unreadable/degenerate crops
            out_rows.append({**r, "error": str(exc)[:120]})
            continue
        ret = resp.get("retrieval") or {}
        out_rows.append({
            **r,
            "pred_script": resp["script"],
            "script_conf": resp["script_confidence"],
            "top_family": resp["predictions"][0]["family"],
            "top_conf": resp["predictions"][0]["confidence"],
            "grouped_top_conf": resp["grouped_predictions"][0]["confidence"],
            "match_quality": resp["match_quality"],
            "uncertain": resp["uncertain"],
            "unknown_font": ret.get("unknown_font"),
            "max_similarity": ret.get("max_similarity"),
        })
        if (i + 1) % 100 == 0:
            print(f"  scored {i + 1}/{len(sample)}")
    out = ROOT / "scores.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()), extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    print(f"{len(out_rows)} scored -> {out}")


def report() -> None:
    with open(ROOT / "scores.csv") as fh:
        rows = [r for r in csv.DictReader(fh) if not r.get("error")]
    per_script: dict[str, dict] = {}
    for script in sorted({r["script"] for r in rows}):
        rs = [r for r in rows if r["script"] == script]
        acc = sum(r["pred_script"] == script for r in rs) / len(rs)
        unk = sum(r["unknown_font"] == "True" for r in rs) / len(rs)
        hiconf = sum(float(r["grouped_top_conf"]) >= 0.70 for r in rs) / len(rs)
        per_script[script] = {"n": len(rs), "script_top1": round(acc, 4),
                              "unknown_font_rate": round(unk, 4),
                              "family_hiconf_rate": round(hiconf, 4)}
    total = sum(v["n"] for v in per_script.values())
    overall = sum(v["script_top1"] * v["n"] for v in per_script.values()) / total
    confusions = Counter((r["script"], r["pred_script"]) for r in rows
                         if r["pred_script"] != r["script"])
    rep = {
        "n_scored": total,
        "script_top1_overall": round(overall, 4),
        "per_script": per_script,
        "top_confusions": [
            {"true": t, "pred": p, "n": n}
            for (t, p), n in confusions.most_common(12)],
    }
    REPORT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prep", "prep-train", "score", "report"])
    ap.add_argument("--per-lang", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--repo", default="loopdesk-ai/lipika")
    ap.add_argument("--run", default=None,
                    help="score with a local run dir instead of the HF repo")
    args = ap.parse_args()
    if args.stage == "prep":
        prep()
    elif args.stage == "prep-train":
        prep_train()
    elif args.stage == "score":
        score(args.per_lang, args.seed, args.repo, args.run)
    else:
        report()


if __name__ == "__main__":
    main()
