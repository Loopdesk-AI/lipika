"""P1 fontclip-indic training data pipeline.

Three pieces:

1. ``build_records`` — file-level label records. Starts from the fused
   family attributes (attributes.json) and applies the per-FILE overrides
   mandated by the P0b audit: heavy/thin from the file's weight_class
   (multi-weight families only — single-weight families keep the fused,
   density-floored family score), condensed/wide from width_class, and
   slanted from is_italic. Holds out 30 families (stratified by primary
   script, seed 42) and writes records.json + split.json.

2. ``PromptSampler`` — natural-language prompt generator: 1-3 positive
   attributes sampled proportional to score (+0.2 geta), "very X" for
   scores >= 75, occasional "not X" negatives from scores <= 25, script
   name usually included ("a heavy round Devanagari font").

3. ``FontClipDataset`` — on-the-fly render dataset. Each item picks a
   (file, script, text) combo, renders black-on-white, pastes onto a
   canvas, then applies FontCLIP-style augs (RandomResizedCrop 224 with
   scale >= 0.35, color jitter, random grayscale). Returns (tensor,
   prompt, record). Base renders are LRU-cached per worker.

Usage:
  python -m fontrecog.fontclip.data records          # records.json + split.json
  python -m fontrecog.fontclip.data val              # pre-render fixed val set
  python -m fontrecog.fontclip.data smoke            # render a preview grid
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from PIL import Image

# --- per-file override maps (P0b audit fix #1) -------------------------------

WEIGHT_MAP = {  # weight_class -> (heavy, thin)
    100: (5, 95), 200: (10, 85), 250: (12, 82), 275: (15, 80),
    300: (20, 70), 400: (35, 35), 500: (50, 25), 600: (65, 15),
    700: (78, 10), 800: (88, 5), 900: (95, 3),
}
WIDTH_MAP = {  # width_class -> (condensed, wide); 5 = keep family score
    3: (85, 0), 4: (65, 10), 6: (5, 70), 7: (0, 85),
}

SCRIPT_NAMES = {
    "latin": "Latin", "devanagari": "Devanagari", "bengali": "Bengali",
    "gurmukhi": "Gurmukhi", "gujarati": "Gujarati", "odia": "Odia",
    "tamil": "Tamil", "telugu": "Telugu", "kannada": "Kannada",
    "malayalam": "Malayalam", "perso_arabic": "Perso-Arabic",
    "ol_chiki": "Ol Chiki", "meetei_mayek": "Meetei Mayek",
    "syloti_nagri": "Syloti Nagri",
}

HELD_OUT_N = 30
SEED = 42

# natural-language surface forms for awkward vocab tokens
ATTR_PHRASES = {
    "rounded-terminals": "with rounded terminals",
    "display-poster": "made for posters and big headlines",
    "book-text": "made for long body text",
    "retro-DTP": "in retro 90s desktop-publishing style",
    "decorative-outline": "with a decorative outline",
    "high-contrast": "high-contrast",
    "monospace": "monospaced",
}
_POST_NOMINAL = {"rounded-terminals", "display-poster", "book-text",
                 "retro-DTP", "decorative-outline"}


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def attr_probe(attr: str) -> str:
    """Single canonical probe prompt for an attribute."""
    if attr in _POST_NOMINAL:
        return f"a font {ATTR_PHRASES[attr]}"
    w = ATTR_PHRASES.get(attr, attr)
    return f"{_article(w)} {w} font"


# --- records ------------------------------------------------------------------

def _texts_for(script: str) -> list[str]:
    """5-10 training strings per script: shaping-stress lines + their words."""
    from fontrecog.render.samples import SAMPLES

    lines = list(SAMPLES.get(script, []))
    words: list[str] = []
    for ln in lines:
        for w in ln.split():
            if len(w) >= 2 and w not in words:
                words.append(w)
    combos = [" ".join(words[i:i + 2]) for i in range(0, len(words) - 1, 2)]
    out = lines + combos + words[:4]
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq[:10]


def file_attrs(fam_attrs: dict[str, int], row: dict,
               multi_weight: bool) -> dict[str, int]:
    """Apply per-file overrides on top of fused family attributes."""
    s = dict(fam_attrs)
    wc = int(row["weight_class"] or 400)
    if multi_weight and wc in WEIGHT_MAP:
        s["heavy"], s["thin"] = WEIGHT_MAP[wc]
    wd = int(row["width_class"] or 5)
    if wd in WIDTH_MAP:
        s["condensed"], s["wide"] = WIDTH_MAP[wd]
    if str(row["is_italic"]).lower() in ("true", "1"):
        s["slanted"] = max(s.get("slanted", 0), 85)
    # family-range artifacts: both poles of an axis high is contradictory
    # for a single rendered file (e.g. variable wdth family scoring
    # condensed=85 AND wide=85) -> neutralize both
    for a, b in (("heavy", "thin"), ("condensed", "wide")):
        if s.get(a, 0) >= 55 and s.get(b, 0) >= 55:
            s[a] = s[b] = 20
    return s


def build_records(manifest: Path, attributes: Path, out_dir: Path) -> None:
    import pandas as pd
    from fontrecog.render.samples import SAMPLES

    df = pd.read_csv(manifest).fillna("")
    if "error" in df:
        df = df[df["error"] == ""]
    fam_attrs = json.loads(attributes.read_text())

    # weight-range per family decides whether weight_class is informative
    nweights = df.groupby("family")["weight_class"].nunique().to_dict()

    # stratified 30-family hold-out by primary script
    fam_script: dict[str, str] = {}
    for fam, rows in df.groupby("family"):
        scripts = [s for s in str(rows.iloc[0]["verified_scripts"]).split(",")
                   if s and s != "latin"]
        fam_script[fam] = scripts[0] if scripts else "latin"
    by_script: dict[str, list[str]] = defaultdict(list)
    for fam in sorted(fam_script):
        by_script[fam_script[fam]].append(fam)
    total = len(fam_script)
    rng = random.Random(SEED)
    held: list[str] = []
    for script in sorted(by_script):
        fams = by_script[script]
        k = round(HELD_OUT_N * len(fams) / total)
        held += rng.sample(fams, min(k, len(fams)))
    while len(held) > HELD_OUT_N:
        held.pop()
    if len(held) < HELD_OUT_N:
        pool = [f for f in sorted(fam_script) if f not in held]
        held += rng.sample(pool, HELD_OUT_N - len(held))
    held_set = set(held)

    def rows_to_records(sub: "pd.DataFrame") -> list[dict]:
        recs = []
        for _, r in sub.iterrows():
            fam = r["family"]
            if fam not in fam_attrs:
                continue
            scripts = [s for s in str(r["verified_scripts"]).split(",")
                       if s in SAMPLES]
            if not scripts:
                continue
            recs.append({
                "file": r["file"],
                "family": fam,
                "scripts": scripts,
                "encoding": str(r["encoding"] or "unicode"),
                "attrs": file_attrs(fam_attrs[fam], r, nweights.get(fam, 1) > 1),
            })
        return recs

    train = rows_to_records(df[~df["family"].isin(held_set)])
    val = rows_to_records(df[df["family"].isin(held_set)])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "records.json").write_text(
        json.dumps({"train": train, "val": val}, ensure_ascii=False))
    (out_dir / "split.json").write_text(json.dumps(
        {"seed": SEED, "held_out": sorted(held_set)}, indent=1))
    n_scripts = len({s for r in train for s in r["scripts"]})
    print(f"records: {len(train)} train files / {len(val)} val files "
          f"({len(held_set)} held-out families), {n_scripts} scripts")


# --- prompts ------------------------------------------------------------------

class PromptSampler:
    """Natural-language prompts from a file-level attr dict."""

    TEMPLATES = [
        "{art} {attrs} {script} font{post}",
        "{attrs} {script} typeface{post}",
        "{art} {script} font that looks {attrs}{post}",
        "{art} {attrs} font{post}",          # script sometimes omitted
        "{attrs} lettering{post}",
    ]

    def __init__(self, geta: float = 0.2, neg_p: float = 0.25,
                 attr_freq: dict[str, int] | None = None):
        self.geta = geta
        self.neg_p = neg_p
        self.boost: dict[str, float] = {}
        if attr_freq:
            vals = sorted(v for v in attr_freq.values() if v > 0)
            med = vals[len(vals) // 2] if vals else 1
            self.boost = {a: (med / max(f, 1)) ** 0.5
                          for a, f in attr_freq.items()}

    def __call__(self, attrs: dict[str, int], script: str,
                 rng: random.Random) -> str:
        pos = [(a, v) for a, v in attrs.items() if v >= 60]
        neg = [a for a, v in attrs.items() if v <= 25]
        parts: list[str] = []
        post_parts: list[str] = []
        if pos:
            k = min(rng.randint(1, 3), len(pos))
            weights = [(v / 100 + self.geta) * self.boost.get(a, 1.0)
                       for a, v in pos]
            chosen: list[tuple[str, int]] = []
            cand = list(pos)
            for _ in range(k):
                i = rng.choices(range(len(cand)), weights=weights)[0]
                chosen.append(cand.pop(i))
                weights.pop(i)
            for a, v in chosen:
                if a in _POST_NOMINAL:
                    post_parts.append(ATTR_PHRASES[a])
                    continue
                a = ATTR_PHRASES.get(a, a)
                if v >= 75 and rng.random() < 0.5:
                    parts.append(f"very {a}")
                else:
                    parts.append(a)
        if neg and rng.random() < self.neg_p:
            a = rng.choice(neg)
            if a not in _POST_NOMINAL:
                a = ATTR_PHRASES.get(a, a)
                parts.append(rng.choice([f"not {a}", f"not so {a}"]))
        if not parts and not post_parts:
            parts = ["ordinary"]
        rng.shuffle(parts)
        if parts:
            attrs_txt = (", ".join(parts[:-1])
                         + (" and " if len(parts) > 1 else "") + parts[-1]) \
                if len(parts) > 1 else parts[0]
        else:
            attrs_txt = ""
        post = (" " + " and ".join(post_parts)) if post_parts else ""
        tpl = rng.choice(self.TEMPLATES)
        if not attrs_txt:  # only post-nominal phrases drawn
            tpl = "{art} {script} font{post}"
        out = tpl.format(attrs=attrs_txt, post=post,
                         art=_article(attrs_txt or "font"),
                         script=SCRIPT_NAMES.get(script, script))
        return " ".join(out.split())


# --- rendering + dataset --------------------------------------------------------

@lru_cache(maxsize=16384)
def _base_render(file: str, text: str, encoding: str, px: int):
    from fontrecog.data.legacy_encodings import convert
    from fontrecog.render.engine import render_line

    legacy = encoding != "unicode"
    try:
        return render_line(
            file, convert(text, encoding) if legacy else text,
            px=px, pad=10, strict_coverage=False,
            layout="basic" if legacy else "raqm")
    except Exception:
        return None


def render_sample(rec: dict, script: str, text: str, rng: random.Random,
                  canvas: int = 288) -> Image.Image | None:
    px = rng.choice([56, 64, 72, 84, 96])
    img = _base_render(rec["file"], text, rec["encoding"], px)
    if img is None:
        return None
    if img.width > canvas - 8:
        r = (canvas - 8) / img.width
        img = img.resize((canvas - 8, max(1, int(img.height * r))),
                         Image.LANCZOS)
    if img.height > canvas - 8:
        r = (canvas - 8) / img.height
        img = img.resize((max(1, int(img.width * r)), canvas - 8),
                         Image.LANCZOS)
    sheet = Image.new("RGB", (canvas, canvas), (255, 255, 255))
    # center-biased paste so RandomResizedCrop rarely lands on blank space
    def biased(span: int) -> int:
        if span <= 0:
            return 0
        mid, sd = span / 2, span / 5
        return int(min(max(rng.gauss(mid, sd), 0), span))
    sheet.paste(img, (biased(canvas - img.width), biased(canvas - img.height)))
    return sheet


class FontClipDataset:
    """Torch-style dataset: on-the-fly renders + FontCLIP augs + prompts.

    ``records`` is the "train" (or "val") list from records.json. Epoch
    length = len(combos) * repeat, where combos = file x script x text.
    """

    def __init__(self, records: list[dict], repeat: int = 4,
                 train: bool = True, canvas: int = 288, seed: int = 0):
        self.records = records
        self.repeat = repeat
        self.train = train
        self.canvas = canvas
        self.seed = seed
        freq: dict[str, int] = {}
        for rec in records:
            for a, v in rec["attrs"].items():
                if v >= 60:
                    freq[a] = freq.get(a, 0) + 1
        self.prompts = PromptSampler(attr_freq=freq if train else None)
        self.combos: list[tuple[int, str, str]] = []
        for i, rec in enumerate(records):
            indic = [s for s in rec["scripts"] if s != "latin"]
            for s in rec["scripts"]:
                texts = _texts_for(s)
                if s == "latin" and indic:  # keep Indic-dominant sampling
                    texts = texts[:2]
                for t in texts:
                    self.combos.append((i, s, t))
        import torchvision.transforms as T
        if train:
            self.tf = T.Compose([
                T.RandomResizedCrop(224, scale=(0.35, 1.0),
                                    ratio=(0.8, 1.25)),
                T.ColorJitter(brightness=0.4, contrast=0.4,
                              saturation=0.4, hue=0.1),
                T.RandomGrayscale(p=0.2),
                T.ToTensor(),
                T.Normalize((0.48145466, 0.4578275, 0.40821073),
                            (0.26862954, 0.26130258, 0.27577711)),
            ])
        else:
            self.tf = T.Compose([
                T.Resize(224), T.CenterCrop(224), T.ToTensor(),
                T.Normalize((0.48145466, 0.4578275, 0.40821073),
                            (0.26862954, 0.26130258, 0.27577711)),
            ])

    def __len__(self) -> int:
        return len(self.combos) * self.repeat

    def __getitem__(self, idx: int):
        rng = random.Random((self.seed, idx) if not self.train else None)
        ci = idx % len(self.combos)
        ri, script, text = self.combos[ci]
        rec = self.records[ri]
        img = render_sample(rec, script, text, rng, self.canvas)
        if img is None:  # rare shaping failure -> resample deterministically
            ri2, s2, t2 = self.combos[(ci + 7919) % len(self.combos)]
            rec = self.records[ri2]
            img = render_sample(rec, s2, t2, rng, self.canvas)
            script = s2
            if img is None:
                img = Image.new("RGB", (self.canvas,) * 2, (255, 255, 255))
        prompt = self.prompts(rec["attrs"], script, rng)
        return self.tf(img), prompt, rec["family"], rec["attrs"]


# --- fixed val set ---------------------------------------------------------------

def build_val(records_path: Path, out_dir: Path) -> None:
    data = json.loads(records_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = random.Random(SEED)
    sampler = PromptSampler()
    n = 0
    for rec in data["val"]:
        for script in rec["scripts"]:
            texts = _texts_for(script)[:2]
            for j, text in enumerate(texts):
                img = render_sample(rec, script, text, random.Random(SEED + n),
                                    canvas=288)
                if img is None:
                    continue
                name = f"{n:05d}.png"
                img.save(out_dir / name)
                rows.append({
                    "image": name, "family": rec["family"],
                    "file": rec["file"], "script": script,
                    "attrs": rec["attrs"],
                    "prompt": sampler(rec["attrs"], script, rng),
                })
                n += 1
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print(f"val: {n} images from {len(data['val'])} files -> {out_dir}")


# --- smoke ------------------------------------------------------------------------

def smoke(records_path: Path, out: Path) -> None:
    import torchvision.transforms.functional as F

    data = json.loads(records_path.read_text())
    ds = FontClipDataset(data["train"], repeat=1)
    print(f"dataset: {len(ds.combos)} combos x{ds.repeat} = {len(ds)}/epoch")
    rng = random.Random(0)
    cells = []
    for _ in range(16):
        t, prompt, fam, _attrs = ds[rng.randrange(len(ds))]
        # un-normalize for preview
        import torch
        mean = torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(3, 1, 1)
        std = torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(3, 1, 1)
        cells.append((F.to_pil_image((t * std + mean).clamp(0, 1)),
                      fam, prompt))
    grid = Image.new("RGB", (4 * 234, 4 * 234), (200, 200, 200))
    for i, (im, fam, prompt) in enumerate(cells):
        grid.paste(im, (10 + (i % 4) * 234, 10 + (i // 4) * 234))
        print(f"  [{fam}] {prompt}")
    grid.save(out)
    print(f"preview -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["records", "val", "smoke"])
    ap.add_argument("--manifest", type=Path,
                    default=Path("data/manifest/fonts_manifest.csv"))
    ap.add_argument("--attributes", type=Path,
                    default=Path("data/fontclip/attributes.json"))
    ap.add_argument("--records", type=Path,
                    default=Path("data/fontclip/records.json"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.cmd == "records":
        build_records(args.manifest, args.attributes,
                      args.records.parent)
    elif args.cmd == "val":
        build_val(args.records, args.out or Path("data/fontclip/val"))
    else:
        smoke(args.records, args.out or Path("/tmp/fontclip_smoke.png"))


if __name__ == "__main__":
    main()
