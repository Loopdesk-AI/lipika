"""Phase R3: in-the-wild eval on real web screenshots (plan.md).

Unlike R1 (we render known fonts through Chrome), R3 screenshots *live
sites* whose webfonts were verified by CSS inspection — real typography,
real layouts, real compression. Ground truth is the site's @font-face.

Workflow (screenshots taken separately with headless Chrome):
  1. crop   — cut the spec'd text boxes out of each screenshot
  2. score  — POST each crop to the prod predict endpoint, score both
              channels (classifier top-k + retrieval nearest) against the
              acceptable-family set, write r3_report.json

    .venv/bin/python -m fontrecog.eval.r3_wild --shots /tmp/r3 crop
    .venv/bin/python -m fontrecog.eval.r3_wild --shots /tmp/r3 score

News-site ground truth is *site-level* (the font the site declares for its
Indic text); crops avoid ads/images/latin chrome. GF specimen pages give
exact single-family ground truth. `strict` = the declared family;
`accept` additionally allows aliases (Noto Sans ↔ Noto Sans Devanagari),
same-series siblings, and known near-identical designs (nastaliq faces).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import requests
from PIL import Image

PREDICT_URL = "https://loopdesk-ai--fontrecog-serve-fontrecogservice-predict.modal.run"


@dataclass
class Shot:
    png: str                      # screenshot filename under --shots
    strict: list[str]             # declared family/families (site CSS)
    accept: list[str]             # strict + aliases/series-level matches
    script: str
    kind: str                     # "news" | "specimen"
    approx_gt: bool = False       # site mixes fonts / custom variant
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)


NOTO_DEVA = ["Noto Sans Devanagari", "Noto Sans"]  # pixel-identical alias

SPEC: list[Shot] = [
    Shot("amarujala.png", ["Noto Sans Devanagari"], NOTO_DEVA, "devanagari", "news",
         boxes=[(240, 506, 1254, 570), (368, 656, 800, 816), (954, 656, 1254, 816)]),
    Shot("news18hindi.png", ["Noto Sans Devanagari"], NOTO_DEVA, "devanagari", "news",
         boxes=[(122, 618, 592, 688), (96, 2400, 580, 2560), (122, 698, 592, 800)]),
    Shot("hindutamil.png", ["Mukta Malar"], ["Mukta Malar", "Anek Tamil"], "tamil", "news",
         boxes=[(95, 588, 420, 710), (112, 1274, 1312, 1376), (544, 1536, 992, 1728)]),
    Shot("dinamalar.png", ["Mukta Malar"], ["Mukta Malar", "Anek Tamil", "Mukta"],
         "tamil", "news", approx_gt=True,  # site CSS: Mukta + custom "Anek Dinamalar"
         boxes=[(712, 846, 930, 915), (96, 1136, 512, 1376), (544, 1568, 928, 1792)]),
    Shot("mathrubhumi.png", ["Noto Sans Malayalam"], ["Noto Sans Malayalam"],
         "malayalam", "news",
         boxes=[(96, 320, 480, 410), (96, 864, 480, 1280), (1008, 960, 1408, 1344)]),
    Shot("prajavani.png", ["Anek Kannada"], ["Anek Kannada"], "kannada", "news",
         approx_gt=True,  # body text uses custom Pv* fonts; crops target headlines
         boxes=[(65, 238, 615, 320), (512, 1382, 864, 1696), (90, 1382, 448, 1664)]),
    Shot("jang.png", ["Nafees"],
         ["Nafees", "Jameel Noori Nastaleeq", "Noto Nastaliq Urdu"],  # nastaliq near-dupes
         "perso_arabic", "news", approx_gt=True,
         boxes=[(496, 176, 1376, 320), (800, 560, 1376, 668), (90, 1344, 736, 1696)]),
    # Google Fonts specimen pages — exact ground truth, real browser render.
    Shot("gf_mandali.png", ["Mandali"], ["Mandali"], "telugu", "specimen",
         boxes=[(176, 416, 1376, 768), (176, 1072, 1376, 1120), (154, 2208, 1376, 2272)]),
    Shot("gf_hindsiliguri.png", ["Hind Siliguri"], ["Hind Siliguri"], "bengali", "specimen",
         boxes=[(192, 432, 1344, 736), (176, 992, 1376, 1040), (154, 2138, 1376, 2208)]),
    Shot("gf_muktamahee.png", ["Mukta Mahee"], ["Mukta Mahee"], "gurmukhi", "specimen",
         boxes=[(192, 432, 1344, 720), (176, 986, 1344, 1030), (154, 2000, 1376, 2240)]),
    Shot("gf_shrikhand.png", ["Shrikhand"], ["Shrikhand"], "gujarati", "specimen",
         boxes=[(154, 432, 1376, 752), (176, 1040, 1344, 1152), (154, 1824, 1376, 2016)]),
    Shot("gf_balooodia.png", ["Baloo Bhaina 2"], ["Baloo Bhaina 2"], "odia", "specimen",
         boxes=[(154, 416, 1376, 768), (448, 1088, 1344, 1344), (154, 2160, 1376, 2336)]),
]


def crop_all(shots_dir: Path, dpr: int = 1, kind: str = "all") -> list[Path]:
    out_dir = shots_dir / "crops"
    out_dir.mkdir(exist_ok=True)
    paths = []
    for shot in SPEC:
        if kind != "all" and shot.kind != kind:
            continue
        img = Image.open(shots_dir / shot.png).convert("RGB")
        for i, box in enumerate(shot.boxes):
            crop = img.crop(tuple(v * dpr for v in box))
            p = out_dir / f"{Path(shot.png).stem}_{i}.png"
            crop.save(p)
            paths.append(p)
    return paths


def montage(shots_dir: Path) -> Path:
    """Stack all crops (scaled to 700px wide) into one proof sheet."""
    crops = sorted((shots_dir / "crops").glob("*.png"))
    tiles = []
    for p in crops:
        im = Image.open(p)
        w, h = im.size
        nw = 700
        im = im.resize((nw, max(1, int(h * nw / w))))
        tiles.append((p.name, im))
    pad, label_h = 8, 22
    total_h = sum(im.height + label_h + pad for _, im in tiles)
    sheet = Image.new("RGB", (700 + 2 * pad, total_h + pad), "white")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(sheet)
    y = pad
    for name, im in tiles:
        draw.text((pad, y), name, fill="red")
        sheet.paste(im, (pad, y + label_h))
        y += im.height + label_h + pad
    out = shots_dir / "crops_montage.png"
    sheet.save(out)
    return out


def predict(png: Path) -> dict:
    b64 = base64.b64encode(png.read_bytes()).decode()
    r = requests.post(PREDICT_URL, json={"image_b64": b64}, timeout=120)
    r.raise_for_status()
    return r.json()


def score(shots_dir: Path, kind: str = "all") -> dict:
    rows = []
    for shot in SPEC:
        if kind != "all" and shot.kind != kind:
            continue
        for i in range(len(shot.boxes)):
            p = shots_dir / "crops" / f"{Path(shot.png).stem}_{i}.png"
            resp = predict(p)
            cls = [pr["family"] for pr in resp.get("predictions", [])]
            retr = [m["family"] for m in resp.get("retrieval", {}).get("nearest", [])]
            row = {
                "crop": p.name, "site": Path(shot.png).stem, "kind": shot.kind,
                "gt_script": shot.script, "strict": shot.strict, "accept": shot.accept,
                "approx_gt": shot.approx_gt,
                "pred_script": resp.get("script"),
                "script_ok": resp.get("script") == shot.script,
                "cls_top5": cls[:5], "retr_top5": retr[:5],
                "cls_top1_strict": bool(cls) and cls[0] in shot.strict,
                "cls_top1_accept": bool(cls) and cls[0] in shot.accept,
                "cls_top5_accept": any(f in shot.accept for f in cls[:5]),
                "retr_top1_strict": bool(retr) and retr[0] in shot.strict,
                "retr_top1_accept": bool(retr) and retr[0] in shot.accept,
                "retr_top5_accept": any(f in shot.accept for f in retr[:5]),
                "either_top1_accept": (bool(cls) and cls[0] in shot.accept)
                                      or (bool(retr) and retr[0] in shot.accept),
                "unknown_font": resp.get("retrieval", {}).get("unknown_font"),
            }
            rows.append(row)
            print(f"{p.name:28s} script={row['pred_script']:<12} "
                  f"cls1={cls[0] if cls else '-':<24} retr1={retr[0] if retr else '-':<24} "
                  f"ok={'Y' if row['either_top1_accept'] else 'n'}")

    def rate(key: str, subset=None) -> float:
        sel = [r for r in rows if subset is None or r["kind"] == subset]
        return round(sum(r[key] for r in sel) / max(1, len(sel)), 4)

    summary = {
        "n_crops": len(rows),
        "script_acc": rate("script_ok"),
        "cls_top1_accept": rate("cls_top1_accept"),
        "cls_top5_accept": rate("cls_top5_accept"),
        "retr_top1_accept": rate("retr_top1_accept"),
        "retr_top5_accept": rate("retr_top5_accept"),
        "either_top1_accept": rate("either_top1_accept"),
        "news_either_top1": rate("either_top1_accept", "news"),
        "specimen_either_top1": rate("either_top1_accept", "specimen"),
    }
    report = {"summary": summary, "rows": rows}
    out = shots_dir / "r3_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nSummary:", json.dumps(summary, indent=2))
    print(f"Report -> {out}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["crop", "score"])
    ap.add_argument("--shots", type=Path, default=Path("/tmp/r3"))
    ap.add_argument("--dpr", type=int, default=1, help="box scale (screenshot DPR)")
    ap.add_argument("--kind", choices=["all", "news", "specimen"], default="all")
    args = ap.parse_args()
    if args.cmd == "crop":
        paths = crop_all(args.shots, dpr=args.dpr, kind=args.kind)
        print(f"{len(paths)} crops -> {args.shots / 'crops'}")
        print(f"montage -> {montage(args.shots)}")
    else:
        score(args.shots, kind=args.kind)


if __name__ == "__main__":
    main()
