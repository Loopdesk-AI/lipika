"""Text sampling from the per-script train/val pools (Phase 3).

A sampled "line" mixes 1–5 units — words, a real bigram, numerals — from the
requested split's pools, so crops see realistic word shapes, spacing and
digits. Stress strings (train only) keep rare conjuncts in the distribution.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

POOL_DIR = Path("data/corpus/pools")


class TextSampler:
    def __init__(self, pool_dir: Path = POOL_DIR):
        self.pools: dict[str, dict] = {}
        for path in sorted(pool_dir.glob("*.json")):
            self.pools[path.stem] = json.loads(path.read_text())

    def scripts(self) -> list[str]:
        return [s for s, p in self.pools.items() if p.get("train_words")]

    def sample(self, script: str, split: str, rng: random.Random) -> str:
        p = self.pools[script]
        words = p[f"{split}_words"]
        bigrams = p[f"{split}_bigrams"]
        numerals = p[f"{split}_numerals"]
        stress = p.get("stress_train", []) if split == "train" else []

        r = rng.random()
        if r < 0.12 and numerals:
            return rng.choice(numerals)
        if r < 0.25 and bigrams:
            return rng.choice(bigrams)
        if r < 0.29 and stress:
            return rng.choice(stress)

        n = rng.choices([1, 2, 3, 4, 5], weights=[30, 30, 20, 12, 8])[0]
        units = [rng.choice(words) for _ in range(n)]
        if rng.random() < 0.12 and numerals:  # sprinkle a number into the line
            units.insert(rng.randrange(len(units) + 1), rng.choice(numerals))
        return " ".join(units)
