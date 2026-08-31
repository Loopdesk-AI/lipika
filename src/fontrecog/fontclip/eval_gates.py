"""P3 gate evaluator for fontclip-indic.

Four gates (fontclip_plan.md):
  G1  retrieval P@5 on the 50 frozen queries >= 0.6 AND >= 2x zero-shot
  G2  Spearman >= 0.5 (mean over key attrs) on held-out families
  G3  cross-script consistency: same-family different-script cosine >= 0.85
  G4  bold-above-light: heavy file beats light file for "heavy" text >= 95%

Index = one deterministic render per (family, script) for all families;
G2 uses held-out families only; G4 uses per-file weight pairs.

Run via modal_fontclip.py::eval_remote(run_name), or locally with a GPU:
  python -m fontrecog.fontclip.eval_gates --ckpt runs/fontclip/fc-v1/best
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

KEY_ATTRS = [
    "heavy", "thin", "condensed", "wide", "slanted", "round", "angular",
    "geometric", "monolinear", "calligraphic", "handwritten", "decorative",
    "elegant", "playful", "formal", "serif", "sans-serif", "high-contrast",
]

SCRIPT_NAMES = {
    "latin": "Latin", "devanagari": "Devanagari", "bengali": "Bengali",
    "gurmukhi": "Gurmukhi", "gujarati": "Gujarati", "odia": "Odia",
    "tamil": "Tamil", "telugu": "Telugu", "kannada": "Kannada",
    "malayalam": "Malayalam", "perso_arabic": "Perso-Arabic",
    "ol_chiki": "Ol Chiki", "meetei_mayek": "Meetei Mayek",
    "syloti_nagri": "Syloti Nagri",
}
NAME2SCRIPT = {v: k for k, v in SCRIPT_NAMES.items()}


def render_fixed(file: str, encoding: str, script: str,
                 canvas: int = 288, px: int = 72) -> Image.Image | None:
    """Deterministic centered render for index/eval embeddings."""
    from fontrecog.fontclip.data import _base_render

    from fontrecog.render.samples import SAMPLES
    texts = SAMPLES.get(script)
    if not texts:
        return None
    img = _base_render(file, texts[0], encoding, px)
    if img is None:
        return None
    for dim in (0, 1):
        if img.size[dim] > canvas - 8:
            r = (canvas - 8) / img.size[dim]
            img = img.resize((max(1, int(img.width * r)),
                              max(1, int(img.height * r))), Image.LANCZOS)
    sheet = Image.new("RGB", (canvas, canvas), (255, 255, 255))
    sheet.paste(img, ((canvas - img.width) // 2, (canvas - img.height) // 2))
    return sheet


class Embedder:
    def __init__(self, ckpt: str | None, model_id: str, device: str = "cuda"):
        import torch
        import torchvision.transforms as T
        from transformers import CLIPModel, CLIPTokenizerFast

        self.device = device
        model = CLIPModel.from_pretrained(model_id,
                                          torch_dtype=torch.float32)
        if ckpt:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ckpt)
            model = model.merge_and_unload()
        self.model = model.to(device).eval()
        self.tok = CLIPTokenizerFast.from_pretrained(model_id)
        self.tf = T.Compose([
            T.Resize(224), T.CenterCrop(224), T.ToTensor(),
            T.Normalize((0.48145466, 0.4578275, 0.40821073),
                        (0.26862954, 0.26130258, 0.27577711))])

    def images(self, imgs: list[Image.Image]):
        import torch
        import torch.nn.functional as F
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(imgs), 64):
                batch = torch.stack([self.tf(im) for im in imgs[i:i + 64]]
                                    ).to(self.device)
                out.append(self.model.get_image_features(pixel_values=batch))
        return F.normalize(torch.cat(out).float(), dim=-1)

    def texts(self, prompts: list[str]):
        import torch
        import torch.nn.functional as F
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(prompts), 128):
                tok = self.tok(prompts[i:i + 128], padding=True,
                               truncation=True, max_length=77,
                               return_tensors="pt").to(self.device)
                out.append(self.model.get_text_features(**tok))
        return F.normalize(torch.cat(out).float(), dim=-1)


def _spearman(a: list[float], b: list[float]) -> float:
    def rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((x - mb) ** 2 for x in rb) ** 0.5
    return num / (da * db) if da and db else 0.0


def evaluate(ckpt: str | None, model_id: str, manifest: Path,
             attributes: Path, records: Path, queries: Path) -> dict:
    import pandas as pd
    import torch

    emb = Embedder(ckpt, model_id)
    fam_attrs = json.loads(attributes.read_text())
    recs = json.loads(records.read_text())
    all_recs = recs["train"] + recs["val"]
    val_fams = {r["family"] for r in recs["val"]}
    df = pd.read_csv(manifest).fillna("")
    if "error" in df:
        df = df[df["error"] == ""]
    df["weight_class"] = pd.to_numeric(
        df["weight_class"], errors="coerce").fillna(400)

    # ---- family index: rep + heaviest + lightest file per family,
    # rendered per script (a heavy query must be able to hit the heavy face)
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for r in all_recs:
        by_fam[r["family"]].append(r)

    def pick_files(rs: list[dict]) -> list[tuple[str, dict]]:
        def wc(rec):
            row = df[df["file"] == rec["file"]]
            return int(row.iloc[0]["weight_class"]) if len(row) else 400
        plain = [r for r in rs if "Italic" not in r["file"]] or rs
        rep = min(plain, key=lambda r: ("wght" in r["file"],
                                        abs(wc(r) - 400)))
        heavy = max(plain, key=wc)
        light = min(plain, key=wc)
        out = [("rep", rep)]
        if heavy["file"] != rep["file"]:
            out.append(("heavy", heavy))
        if light["file"] != rep["file"] and light["file"] != heavy["file"]:
            out.append(("light", light))
        return out

    entries, imgs = [], []
    for fam in sorted(by_fam):
        for role, r in pick_files(by_fam[fam]):
            for s in r["scripts"]:
                im = render_fixed(r["file"], r["encoding"], s)
                if im is not None:
                    entries.append({"family": fam, "script": s,
                                    "role": role, "rec": r})
                    imgs.append(im)
    E = emb.images(imgs)
    print(f"index: {len(entries)} (family,file,script) entries")

    report: dict = {"index_size": len(entries)}

    # ---- G1: 50 frozen queries, P@5 over retrieved families
    qs = json.loads(queries.read_text())["queries"]
    qe = emb.texts([q["q"] for q in qs])
    sim = qe @ E.T
    fam_scripts: dict[str, set] = defaultdict(set)
    for r in all_recs:
        fam_scripts[r["family"]].update(r["scripts"])
    p_at_5, p_norm = [], []
    per_q = []
    n_unanswerable = 0
    for i, q in enumerate(qs):
        qscript = NAME2SCRIPT.get(q["script"], q["script"].lower())

        def relevant(f: str) -> bool:
            a = fam_attrs.get(f, {})
            if qscript not in fam_scripts[f]:
                return False
            if any(a.get(x, 0) < 60 for x in q["required"]):
                return False
            if any(a.get(x, 0) > 40 for x in q["forbidden"]):
                return False
            return True

        n_rel = sum(relevant(f) for f in fam_scripts)
        if n_rel == 0:  # unanswerable under frozen thresholds: skip
            n_unanswerable += 1
            per_q.append({"q": q["q"], "p@5": None, "n_rel": 0})
            continue
        seen, fams = set(), []
        for j in sim[i].argsort(descending=True).tolist():
            f = entries[j]["family"]
            if f not in seen:
                seen.add(f)
                fams.append(f)
            if len(fams) == 5:
                break
        hits = sum(relevant(f) for f in fams)
        p = hits / 5
        p_at_5.append(p)
        p_norm.append(hits / min(n_rel, 5))  # oracle-normalized
        per_q.append({"q": q["q"], "p@5": p, "n_rel": n_rel, "top5": fams})
    report["G1_p_at_5"] = sum(p_at_5) / len(p_at_5)
    report["G1_p_at_5_norm"] = sum(p_norm) / len(p_norm)
    report["G1_answerable"] = len(p_at_5)
    report["G1_unanswerable"] = n_unanswerable
    report["G1_per_query"] = per_q

    # ---- G2: attribute Spearman on held-out families (primary-script entry)
    from fontrecog.fontclip.data import ATTR_PHRASES, _POST_NOMINAL, _article

    def attr_prompts(a: str) -> list[str]:
        if a in _POST_NOMINAL:
            p = ATTR_PHRASES[a]
            return [f"a font {p}", f"a typeface {p}", f"lettering {p}"]
        w = ATTR_PHRASES.get(a, a)
        return [f"{_article(w)} {w} font", f"a very {w} typeface",
                f"{w} lettering"]

    val_idx = {}
    for k, e in enumerate(entries):
        if (e["family"] in val_fams and e["role"] == "rep"
                and e["family"] not in val_idx):
            val_idx[e["family"]] = k
    fams2 = sorted(val_idx)
    VE = E[[val_idx[f] for f in fams2]]
    spear = {}
    for a in KEY_ATTRS:
        # gold = file-level attrs of the rendered rep file (P0b audit:
        # family-range scores don't describe a single render)
        gold = [entries[val_idx[f]]["rec"]["attrs"].get(a, 50)
                for f in fams2]
        mu = sum(gold) / len(gold)
        sd = (sum((g - mu) ** 2 for g in gold) / len(gold)) ** 0.5
        if len(set(gold)) < 4 or sd < 10:
            continue  # label-starved on held-out set: not measurable
        if len(set(gold)) < 2:
            continue
        at = emb.texts(attr_prompts(a)).mean(dim=0, keepdim=True)
        import torch.nn.functional as _F
        at = _F.normalize(at, dim=-1)
        sims2 = (at @ VE.T)[0].tolist()
        spear[a] = _spearman(sims2, [float(g) for g in gold])
    report["G2_spearman"] = {k: round(v, 3) for k, v in spear.items()}
    report["G2_mean"] = sum(spear.values()) / len(spear)

    # ---- G3: cross-script cosine for multi-script families (rep files,
    # different-script pairs only)
    fam_entries = defaultdict(list)
    for k, e in enumerate(entries):
        if e["role"] == "rep":
            fam_entries[e["family"]].append(k)
    cos = []
    for fam, ks in fam_entries.items():
        if len(ks) < 2:
            continue
        sub = E[ks]
        m = sub @ sub.T
        n = len(ks)
        cos += [m[i, j].item() for i in range(n) for j in range(i + 1, n)
                if entries[ks[i]]["script"] != entries[ks[j]]["script"]]
    report["G3_cross_script_cos"] = sum(cos) / len(cos) if cos else None

    # ---- G4: bold-above-light on per-file weight pairs
    pairs = []
    for fam, rows in df.groupby("family"):
        rows = rows[rows["is_italic"].astype(str).str.lower() != "true"]
        heavy = rows[rows["weight_class"] >= 700]
        light = rows[rows["weight_class"] <= 300]
        if len(heavy) and len(light):
            pairs.append((fam,
                          heavy.sort_values("weight_class").iloc[-1],
                          light.sort_values("weight_class").iloc[0]))
    ok = tot = 0
    hv_txt = emb.texts(["a very heavy bold font", "a thin light font"])
    for fam, h, l in pairs:
        rec = next((r for r in all_recs if r["family"] == fam), None)
        if rec is None:
            continue
        script = rec["scripts"][0]
        enc = rec["encoding"]
        ih = render_fixed(h["file"], enc, script)
        il = render_fixed(l["file"], enc, script)
        if ih is None or il is None:
            continue
        fe = emb.images([ih, il])
        s = (hv_txt @ fe.T)
        tot += 2
        ok += int(s[0, 0] > s[0, 1]) + int(s[1, 1] > s[1, 0])
    report["G4_bold_above_light"] = ok / tot if tot else None
    report["G4_pairs"] = len(pairs)

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=None,
                    help="peft adapter dir; omit for zero-shot baseline")
    ap.add_argument("--model-id", default="openai/clip-vit-large-patch14")
    ap.add_argument("--manifest", type=Path,
                    default=Path("data/manifest/fonts_manifest.csv"))
    ap.add_argument("--attributes", type=Path,
                    default=Path("data/fontclip/attributes.json"))
    ap.add_argument("--records", type=Path,
                    default=Path("data/fontclip/records.json"))
    ap.add_argument("--queries", type=Path,
                    default=Path("data/fontclip/eval_queries_frozen.json"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rep = evaluate(args.ckpt, args.model_id, args.manifest, args.attributes,
                   args.records, args.queries)
    slim = {k: v for k, v in rep.items() if k != "G1_per_query"}
    print(json.dumps(slim, indent=1))
    if args.out:
        args.out.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
