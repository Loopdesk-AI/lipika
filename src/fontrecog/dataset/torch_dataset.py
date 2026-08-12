"""PyTorch IterableDataset over the synthesis pipeline.

This module imports torch (install the `[train]` extra); everything else in
`fontrecog.dataset` stays torch-free. The class is defined at module level so
DataLoader workers can pickle it under the macOS/Windows `spawn` start method.
Each worker derives an independent RNG stream from (base_seed, worker_id).

v1.1: `real_root`/`real_frac` mix pre-generated Chrome/CoreText crops
(eval/build_real_train.py) into the stream — the direct attack on the
synthetic->real domain gap measured by R1. v2.6: real_root accepts a
comma-separated list; rows with an empty `family` are script-only
supervision (real photos, e.g. IndicSTR12) carrying family_idx = -1 —
compute_losses masks every head except script for them.

Usage:
    from fontrecog.dataset.torch_dataset import SynthDataset
    loader = DataLoader(SynthDataset("train"), batch_size=64, num_workers=8,
                        persistent_workers=True, pin_memory=True)
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

from fontrecog.dataset.synthesis import MANIFEST, build_sampler


class SynthDataset(IterableDataset):
    """Infinite stream of (image CHW float32 in [0,1], labels dict)."""

    def __init__(self, split: str = "train", strength: float = 1.0,
                 base_seed: int = 1234,
                 manifest_path: Path = MANIFEST,
                 families: list[str] | None = None,
                 real_root: str | Path | None = None,
                 real_frac: float = 0.0) -> None:
        self.split = split
        self.strength = strength
        self.base_seed = base_seed
        self.manifest_path = manifest_path
        self.families = families
        self.real_roots = ([Path(p) for p in str(real_root).split(",") if p]
                           if real_root else [])
        self.real_frac = real_frac
        self._sampler = None  # built lazily inside each worker process
        self._real_rows: list[dict] | None = None

    @property
    def label_space(self):
        return self._get_sampler().labels

    def _get_sampler(self):
        if self._sampler is None:
            self._sampler = build_sampler(self.split, self.strength,
                                          self.manifest_path, self.families)
        return self._sampler

    def _get_real_rows(self) -> list[dict]:
        """Real-crop label rows remapped by *name* through this run's space.

        family == "" marks script-only rows: family_idx becomes -1 (losses
        masked in compute_losses) and weight/italic are placeholders.
        """
        if self._real_rows is None:
            space = self.label_space
            self._real_rows = []
            for root in self.real_roots:
                with open(root / "labels.csv") as fh:
                    for r in csv.DictReader(fh):
                        if r["script"] not in space.script_to_idx:
                            continue
                        fam = r.get("family", "")
                        if fam:
                            if fam not in space.family_to_idx:
                                continue
                            fam_idx = space.family_to_idx[fam]
                        else:
                            fam_idx = -1
                        self._real_rows.append(
                            {"path": root / "images" / r["image"],
                             "family_idx": fam_idx,
                             "script_idx": space.script_to_idx[r["script"]],
                             "weight": float(r.get("weight") or 0.5),
                             "width": float(r.get("width") or 100.0),
                             "italic": float(r.get("italic") or 0.0)})
        return self._real_rows

    def _real_sample(self, rng: random.Random) -> tuple:
        r = rng.choice(self._get_real_rows())
        img = np.array(Image.open(r["path"]).convert("RGB"))
        return img, r

    def __iter__(self):
        info = get_worker_info()
        worker_id = info.id if info else 0
        rng = random.Random(f"{self.base_seed}:worker{worker_id}")
        sampler = self._get_sampler()
        use_real = bool(self.real_roots) and self.real_frac > 0
        while True:
            if use_real and rng.random() < self.real_frac:
                img, labels = self._real_sample(rng)
            else:
                img, labels = sampler.make_sample(rng)
            x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            y = {
                "family_idx": torch.tensor(labels["family_idx"], dtype=torch.long),
                "script_idx": torch.tensor(labels["script_idx"], dtype=torch.long),
                "weight": torch.tensor(labels["weight"], dtype=torch.float32),
                "width": torch.tensor(labels["width"], dtype=torch.float32),
                "italic": torch.tensor(labels["italic"], dtype=torch.float32),
            }
            yield x, y

    def __getstate__(self):
        # sampler holds pandas frames + font caches: rebuild per worker
        state = self.__dict__.copy()
        state["_sampler"] = None
        state["_real_rows"] = None
        return state
