"""Phase 2: build disjoint train/val text pools per script (plan.md D6/B13).

From the raw Wikipedia cache (`data/corpus/raw/<lang>.jsonl`) this derives,
per script:
  - frequency-ranked words   (tokens ≥90% inside the script's Unicode blocks)
  - real adjacent bigrams    (both words in the same split — strict disjointness)
  - synthetic numerals       (native digits + ASCII, ₹/%, decimals, years)
  - stress strings           (curated conjunct lists — train only)

Split is deterministic by md5(word): ~10% of word types go to val, and a val
bigram may only contain val words (train likewise), so no string — and no
word — ever crosses the split (D6).

Usage:
  python -m fontrecog.data.build_text_pools [--top-words 6000] [--top-bigrams 3000]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from fontrecog.data.constants import (
    SCRIPT_BLOCKS,
    SCRIPT_DIGITS,
    SCRIPT_WIKI_LANGS,
)
from fontrecog.render.samples import SAMPLES

RAW_DIR = Path("data/corpus/raw")
POOL_DIR = Path("data/corpus/pools")

_JOINERS = {0x200C, 0x200D}
_SEGMENT_SPLIT = re.compile(r"[।॥۔.!?\n;:،]+")
_TOKEN_SPLIT = re.compile(r"[\s\u200b]+")
_STRIP_PUNCT = "\"'“”‘’(){}\\[\\]<>«»,–—-_/\\\\|*#@&%+=~`।॥۔.!?;:،٪é"


def _in_blocks(cp: int, blocks: list[tuple[int, int]]) -> bool:
    return any(lo <= cp <= hi for lo, hi in blocks)


def script_word(token: str, blocks: list[tuple[int, int]]) -> str | None:
    """Return the cleaned token if it is a genuine word of this script."""
    token = token.strip(_STRIP_PUNCT)
    if not 2 <= len(token) <= 24:
        return None
    core = [ord(c) for c in token if ord(c) not in _JOINERS]
    if not core:
        return None
    inside = sum(1 for cp in core if _in_blocks(cp, blocks))
    return token if inside / len(core) >= 0.9 else None


def split_of(text: str) -> str:
    return "val" if int(hashlib.md5(text.encode()).hexdigest(), 16) % 10 == 0 else "train"


def make_numerals(script: str, n: int, rng: random.Random) -> list[str]:
    native = SCRIPT_DIGITS[script]
    out = []
    for _ in range(n):
        digits = native if rng.random() < 0.6 else "0123456789"
        kind = rng.random()
        if kind < 0.35:                                   # plain integer
            s = "".join(rng.choice(digits) for _ in range(rng.randint(1, 6)))
        elif kind < 0.55:                                 # year-like
            s = "".join(rng.choice(digits) for _ in range(4))
        elif kind < 0.75:                                 # decimal
            s = ("".join(rng.choice(digits) for _ in range(rng.randint(1, 4)))
                 + "." + "".join(rng.choice(digits) for _ in range(rng.randint(1, 2))))
        elif kind < 0.9:                                  # rupee amount
            s = "₹" + "".join(rng.choice(digits) for _ in range(rng.randint(2, 5)))
        else:                                             # percentage
            s = "".join(rng.choice(digits) for _ in range(rng.randint(1, 3))) + "%"
        out.append(s)
    return sorted(set(out))


def build_script_pool(script: str, top_words: int, top_bigrams: int) -> dict:
    blocks = SCRIPT_BLOCKS[script]
    word_counts: Counter[str] = Counter()
    bigram_counts: Counter[tuple[str, str]] = Counter()

    for lang in SCRIPT_WIKI_LANGS[script]:
        path = RAW_DIR / f"{lang}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            try:
                text = unicodedata.normalize("NFC", json.loads(line)["extract"])
            except (json.JSONDecodeError, KeyError):
                continue
            for segment in _SEGMENT_SPLIT.split(text):
                words = []
                for tok in _TOKEN_SPLIT.split(segment):
                    w = script_word(tok, blocks)
                    if w:
                        words.append(w)
                        word_counts[w] += 1
                bigram_counts.update(zip(words, words[1:]))

    words = [w for w, _ in word_counts.most_common(top_words)]
    pool: dict[str, list[str]] = {
        "train_words": [], "val_words": [],
        "train_bigrams": [], "val_bigrams": [],
    }
    side = {w: split_of(w) for w in words}
    for w in words:
        pool[f"{side[w]}_words"].append(w)

    kept = set(words)
    for (a, b), _ in bigram_counts.most_common():
        if len(pool["train_bigrams"]) >= top_bigrams and pool["val_bigrams"]:
            break
        if a in kept and b in kept and side[a] == side[b]:
            bucket = f"{side[a]}_bigrams"
            if len(pool[bucket]) < (top_bigrams if side[a] == "train" else top_bigrams // 5):
                pool[bucket].append(f"{a} {b}")

    rng = random.Random(f"numerals:{script}")
    numerals = make_numerals(script, 400, rng)
    pool["train_numerals"] = [s for s in numerals if split_of(s) == "train"]
    pool["val_numerals"] = [s for s in numerals if split_of(s) == "val"]
    pool["stress_train"] = SAMPLES[script]

    pool_meta = {
        "script": script,
        "source_langs": SCRIPT_WIKI_LANGS[script],
        "word_types_seen": len(word_counts),
        "word_tokens_seen": sum(word_counts.values()),
        **{k: len(v) for k, v in pool.items()},
    }
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    (POOL_DIR / f"{script}.json").write_text(
        json.dumps({**pool_meta, **pool}, ensure_ascii=False, indent=1))
    return pool_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-words", type=int, default=6000)
    parser.add_argument("--top-bigrams", type=int, default=3000)
    args = parser.parse_args()

    print(f"{'script':<14} {'types':>7} {'tokens':>9} {'trainW':>7} {'valW':>6} "
          f"{'trainB':>7} {'valB':>6}")
    for script in sorted(SCRIPT_BLOCKS):
        if script not in SCRIPT_WIKI_LANGS:
            continue  # e.g. latin: pool built from a wordlist, not wiki text
        m = build_script_pool(script, args.top_words, args.top_bigrams)
        print(f"{script:<14} {m['word_types_seen']:>7} {m['word_tokens_seen']:>9} "
              f"{m['train_words']:>7} {m['val_words']:>6} "
              f"{m['train_bigrams']:>7} {m['val_bigrams']:>6}")
    print(f"\npools: {POOL_DIR}/<script>.json")


if __name__ == "__main__":
    main()
