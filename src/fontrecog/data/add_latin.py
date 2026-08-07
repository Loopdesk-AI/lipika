"""Phase 8 (v1.1): add the `latin` OOD-rejection class to the corpus.

Real users paste English screenshots; v1 (12 Indic scripts) hallucinates an
Indic script + family for them. Fix: a 13th script class trained from the
Latin companion glyphs most corpus fonts already carry.

Two artifacts:
 1. data/corpus/pools/latin.json — word-disjoint train/val pools built from
    the macOS system word list (public-domain web2), with case variety
    (lower / Capitalized / UPPER) so all 52 letterforms are seen.
 2. fonts_manifest.csv verified_scripts += "latin" for unicode-encoded rows
    whose cmap covers >= SCRIPT_MIN_CODEPOINTS['latin'] of A-Z/a-z.
    Legacy (KrutiDev-style) fonts are excluded: their ASCII codepoints map
    to Devanagari shapes, which would poison the class.

    .venv/bin/python -m fontrecog.data.add_latin
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
from fontTools.ttLib import TTFont
from tqdm import tqdm

from fontrecog.data.constants import SCRIPT_BLOCKS, SCRIPT_MIN_CODEPOINTS

MANIFEST = Path("data/manifest/fonts_manifest.csv")
POOL_OUT = Path("data/corpus/pools/latin.json")
WORDS = Path("/usr/share/dict/words")

N_TRAIN, N_VAL = 5000, 600
SEED = 42


def _case_mix(word: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.55:
        return word
    if r < 0.85:
        return word.capitalize()
    return word.upper()


def build_pool() -> None:
    rng = random.Random(SEED)
    raw = [w.strip() for w in WORDS.read_text().splitlines()]
    words = sorted({w.lower() for w in raw
                    if w.isalpha() and w.isascii() and 3 <= len(w) <= 10})
    rng.shuffle(words)
    train_w = words[:N_TRAIN]
    val_w = words[N_TRAIN:N_TRAIN + N_VAL]  # disjoint by construction

    def bigrams(ws: list[str], n: int) -> list[str]:
        return [f"{_case_mix(rng.choice(ws), rng)} {_case_mix(rng.choice(ws), rng)}"
                for _ in range(n)]

    def numerals(n: int) -> list[str]:
        out = []
        for _ in range(n):
            k = rng.randint(1, 6)
            s = "".join(rng.choice("0123456789") for _ in range(k))
            if rng.random() < 0.25 and k >= 4:
                s = f"{s[:-3]},{s[-3:]}"
            out.append(s)
        return out

    pool = {
        "script": "latin",
        "source_langs": ["en"],
        "word_types_seen": len(words),
        "word_tokens_seen": len(words),
        "train_words": [_case_mix(w, rng) for w in train_w],
        "val_words": [_case_mix(w, rng) for w in val_w],
        "train_bigrams": bigrams(train_w, 3000),
        "val_bigrams": bigrams(val_w, 30),
        "train_numerals": numerals(340),
        "val_numerals": numerals(37),
        "stress_train": ["The quick brown fox jumps", "WAVQ Kj fi fl ffi",
                         "Sphinx of black quartz"],
    }
    POOL_OUT.write_text(json.dumps(pool, ensure_ascii=False))
    print(f"latin pool: {len(train_w)} train / {len(val_w)} val words -> {POOL_OUT}")


def latin_covered(path: str) -> bool:
    try:
        font = TTFont(path, lazy=True, fontNumber=0)
        cps = set(font.getBestCmap())
        font.close()
    except Exception:
        return False
    n = sum(1 for a, b in SCRIPT_BLOCKS["latin"]
            for cp in range(a, b + 1) if cp in cps)
    return n >= SCRIPT_MIN_CODEPOINTS["latin"]


def update_manifest() -> None:
    df = pd.read_csv(MANIFEST).fillna("")
    added = 0
    for i, row in tqdm(df.iterrows(), total=len(df), desc="latin cmap"):
        if row["error"] or str(row["encoding"] or "unicode") != "unicode":
            continue
        scripts = [s for s in str(row["verified_scripts"]).split(",") if s]
        if "latin" in scripts or not scripts:
            continue  # idempotent; skip rows with no Indic script either
        if latin_covered(row["file"]):
            df.at[i, "verified_scripts"] = ",".join(scripts + ["latin"])
            added += 1
    df.to_csv(MANIFEST, index=False)
    print(f"latin added to {added} manifest rows")


if __name__ == "__main__":
    build_pool()
    update_manifest()
