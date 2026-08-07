"""Open-set font retrieval over embedding prototypes (plan.md Phase 9 / v2).

The classifier is closed-set over trained families; the index is the
open-set channel. Prototypes are L2-normalized backbone embeddings, one per
(font file, script), each averaged over K synthetic renders. Query scoring
is cosine similarity with a per-family max over prototypes. New fonts join
by appending prototypes — no retraining (``add_fonts.py``).

Exact numpy search: the catalog is ~10^3 vectors × 768 dims — one matmul.
The flat (vectors, rows) layout maps 1:1 onto a FAISS ``IndexFlatIP`` if the
catalog ever outgrows exact search (~50K+ vectors).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def embed_images(model, imgs: list[np.ndarray], device: torch.device,
                 batch_size: int = 96) -> np.ndarray:
    """uint8 HWC images -> L2-normalized backbone embeddings (N, D)."""
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch_size):
            x = torch.stack([
                torch.from_numpy(np.ascontiguousarray(a))
                .permute(2, 0, 1).float() / 255.0
                for a in imgs[i:i + batch_size]]).to(device)
            f = model(x, return_features=True)["features"].cpu().numpy()
            out.append(f)
    v = np.concatenate(out).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-8)


class FontIndex:
    """Flat cosine index: (N, D) unit vectors + parallel metadata rows."""

    def __init__(self, vectors: np.ndarray, rows: list[dict],
                 config: dict | None = None) -> None:
        assert len(vectors) == len(rows)
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.rows = rows
        self.config = config or {}
        self._reindex()

    def _reindex(self) -> None:
        fams = sorted({r["family"] for r in self.rows})
        fmap = {f: i for i, f in enumerate(fams)}
        self.families = fams
        self._codes = np.array([fmap[r["family"]] for r in self.rows],
                               dtype=np.int64)

    # -- persistence ------------------------------------------------------
    @classmethod
    def load(cls, index_dir: str | Path) -> "FontIndex":
        d = Path(index_dir)
        vectors = np.load(d / "index.npz")["vectors"]
        meta = json.loads((d / "index_meta.json").read_text())
        return cls(vectors, meta["rows"], meta.get("config", {}))

    def save(self, index_dir: str | Path) -> None:
        d = Path(index_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "index.npz", vectors=self.vectors)
        self.config["updated_at"] = datetime.now(timezone.utc).isoformat()
        (d / "index_meta.json").write_text(json.dumps(
            {"config": self.config, "rows": self.rows}, indent=1))

    # -- mutation (add_fonts path) ----------------------------------------
    def add(self, vectors: np.ndarray, rows: list[dict]) -> None:
        assert len(vectors) == len(rows)
        v = np.ascontiguousarray(vectors, dtype=np.float32)
        self.vectors = np.concatenate([self.vectors, v])
        self.rows = self.rows + list(rows)
        self._reindex()

    def remove_family(self, family: str) -> int:
        keep = np.array([r["family"] != family for r in self.rows])
        n = int((~keep).sum())
        if n:
            self.vectors = self.vectors[keep]
            self.rows = [r for r, k in zip(self.rows, keep) if k]
            self._reindex()
        return n

    # -- search ------------------------------------------------------------
    def search(self, query: np.ndarray, top_k: int = 5) -> list[dict]:
        """Unit query vector (D,) -> top families by max-prototype cosine."""
        sims = self.vectors @ query.astype(np.float32)
        fam_best = np.full(len(self.families), -2.0, dtype=np.float32)
        np.maximum.at(fam_best, self._codes, sims)
        order = np.argsort(-fam_best)[:top_k]
        hits = []
        for c in order:
            mask = self._codes == c
            i = int(np.flatnonzero(mask)[np.argmax(sims[mask])])
            r = self.rows[i]
            hits.append({
                "family": self.families[c],
                "similarity": round(float(fam_best[c]), 4),
                "script": r.get("script"),
                "weight_class": r.get("weight_class"),
                "is_italic": r.get("is_italic", False),
                "source": r.get("source"),
            })
        return hits
