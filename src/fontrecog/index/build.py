"""Build the prototype index for a trained run (Phase 9 / v2 open-set).

For every manifest (font file × verified Indic script) pair: render K
synthetic samples with the training distribution, embed with the run's
backbone, average the L2-normalized embeddings into one prototype.

    .venv/bin/python -m fontrecog.index.build --run runs/v11-convnextv2-tiny

Writes <run>/index/{index.npz,index_meta.json}. Latin gets no prototypes:
companion Latin glyphs collapse across families and retrieval for the OOD
class is meaningless by design.
"""

from __future__ import annotations

import argparse
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from fontrecog.dataset.synthesis import build_sampler
from fontrecog.index.retrieval import FontIndex, embed_images
from fontrecog.model.net import FontNet

PROTO_K = 12


def load_model(run_dir: Path, device: torch.device) -> tuple[FontNet, dict]:
    ck = torch.load(run_dir / "best.pt", map_location="cpu",
                    weights_only=False)
    import json
    space = json.loads((run_dir / "label_map.json").read_text())
    model = FontNet(ck["backbone"], n_families=ck["n_families"],
                    n_scripts=ck.get("n_scripts", len(space["scripts"])),
                    pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval().to(device)
    return model, ck


def render_prototype_batch(sampler, row, script: str, k: int,
                           rng: random.Random) -> list[np.ndarray]:
    sub = sampler.subset_for_row(row)
    sub.force_script = script
    imgs = []
    for _ in range(k):
        try:
            img, _ = sub.make_sample(rng)
            imgs.append(img)
        except RuntimeError:
            break
    return imgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v11-convnextv2-tiny")
    ap.add_argument("--k", type=int, default=PROTO_K)
    ap.add_argument("--split", default="train")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or (
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu"))
    run_dir = Path(args.run)
    model, ck = load_model(run_dir, device)
    sampler = build_sampler(split=args.split, strength=args.strength)

    vectors, rows = [], []
    t0 = time.time()
    n_pairs = 0
    for _, row in sampler.df.iterrows():
        scripts = [s for s in str(row["verified_scripts"]).split(",")
                   if s in sampler.texts.pools and s != "latin"]
        for script in scripts:
            rng = random.Random(f"proto:{args.seed}:{row['file']}:{script}")
            imgs = render_prototype_batch(sampler, row, script, args.k, rng)
            if not imgs:
                print(f"  skip {row['file']} [{script}] — no renders")
                continue
            emb = embed_images(model, imgs, device)
            proto = emb.mean(0)
            proto /= np.linalg.norm(proto).clip(min=1e-8)
            vectors.append(proto)
            rows.append({
                "family": row["family"],
                "file": row["file"],
                "script": script,
                "weight_class": int(row["weight_class"]),
                "is_italic": bool(row["is_italic"]),
                "source": row.get("source", "corpus"),
                "n_samples": len(imgs),
            })
            n_pairs += 1
            if n_pairs % 100 == 0:
                rate = n_pairs / (time.time() - t0)
                print(f"  {n_pairs} prototypes ({rate:.1f}/s)")

    index = FontIndex(np.stack(vectors), rows, config={
        "run": run_dir.name,
        "backbone": ck["backbone"],
        "dim": int(vectors[0].shape[0]),
        "k": args.k,
        "split": args.split,
        "strength": args.strength,
        "seed": args.seed,
        "unknown_threshold": None,  # calibrated by eval_retrieval.py
        "built_at": datetime.now(timezone.utc).isoformat(),
    })
    index.save(run_dir / "index")
    print(f"index: {len(rows)} prototypes, {len(index.families)} families, "
          f"dim {index.config['dim']}, {time.time() - t0:.0f}s "
          f"-> {run_dir / 'index'}")


if __name__ == "__main__":
    main()
