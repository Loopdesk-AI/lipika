"""Add new font files to a run's retrieval index — no retraining (Phase 9).

    .venv/bin/python -m fontrecog.index.add_fonts \
        --run runs/v11-convnextv2-tiny --fonts new1.ttf new2.ttf \
        [--family "Override Name"] [--replace]

    # families already ingested into the corpus manifest (required for
    # legacy glyph-coded fonts, whose cmaps defeat ad-hoc inspection):
    .venv/bin/python -m fontrecog.index.add_fonts \
        --run runs/v21-convnextv2-tiny --families "DevLys 010" "DevLys 020"

With ``--fonts``, each file is inspected with fontTools (family name,
weight, italic, cmap script verification — same code path as the corpus
manifest). With ``--families``, rows come straight from the training
manifest, so legacy ``encoding`` routing and ``legacy_glyph_coverage``
verification are honored. Either way fonts are rendered K times per
verified Indic script, embedded, and appended as prototypes. The
classifier never sees these families; they surface through the `retrieval`
channel of the API with ``trained: false`` and use the global unknown
threshold (per-family bars are calibration-only, see index/calibrate.py).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fontrecog.data.build_manifest import inspect_font
from fontrecog.dataset.labels import LabelSpace, training_manifest
from fontrecog.dataset.pools import TextSampler
from fontrecog.dataset.synthesis import MANIFEST, FontSampler
from fontrecog.index.build import PROTO_K, load_model, render_prototype_batch
from fontrecog.index.retrieval import FontIndex, embed_images


def manifest_row(path: Path, family: str | None) -> dict:
    row = inspect_font(path)
    row["family"] = family or row["name_family"] or path.stem
    row["encoding"] = "unicode"
    row["source"] = "index-only"
    return row


def rows_from_manifest(families: list[str]) -> list[dict]:
    df = training_manifest(MANIFEST)
    missing = sorted(set(families) - set(df["family"]))
    if missing:
        raise SystemExit(f"not in training manifest: {missing} "
                         "(run build_manifest first)")
    return df[df["family"].isin(families)].to_dict("records")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v11-convnextv2-tiny")
    ap.add_argument("--fonts", nargs="+", default=None,
                    help="ad-hoc font files (inspected on the fly)")
    ap.add_argument("--families", nargs="+", default=None,
                    help="family names already in the training manifest "
                         "(required for legacy glyph-coded fonts)")
    ap.add_argument("--family", default=None,
                    help="override family name (applies to all --fonts)")
    ap.add_argument("--k", type=int, default=PROTO_K)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--replace", action="store_true",
                    help="drop existing prototypes of the same family first")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or (
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu"))
    run_dir = Path(args.run)
    model, _ = load_model(run_dir, device)
    index = FontIndex.load(run_dir / "index")

    if bool(args.fonts) == bool(args.families):
        raise SystemExit("pass exactly one of --fonts / --families")
    if args.fonts:
        rows = [manifest_row(Path(f), args.family) for f in args.fonts]
    else:
        rows = rows_from_manifest(args.families)
    df = pd.DataFrame(rows)
    sampler = FontSampler(df=df, labels=LabelSpace.from_manifest(df),
                          texts=TextSampler(), split="train")
    if sampler.df.empty:
        raise SystemExit("no font covers any pooled script — nothing to add")

    if args.replace:
        for fam in {r["family"] for r in rows}:
            n = index.remove_family(fam)
            if n:
                print(f"replaced {n} existing prototypes of {fam!r}")

    vectors, meta = [], []
    for _, row in sampler.df.iterrows():
        scripts = [s for s in str(row["verified_scripts"]).split(",")
                   if s in sampler.texts.pools and s != "latin"]
        if not scripts:
            print(f"  skip {row['file']} — no pooled Indic script")
            continue
        for script in scripts:
            rng = random.Random(f"proto:{args.seed}:{row['file']}:{script}")
            imgs = render_prototype_batch(sampler, row, script, args.k, rng)
            if not imgs:
                print(f"  skip {row['file']} [{script}] — render failed")
                continue
            emb = embed_images(model, imgs, device)
            proto = emb.mean(0)
            proto /= np.linalg.norm(proto).clip(min=1e-8)
            vectors.append(proto)
            meta.append({
                "family": row["family"],
                "file": row["file"],
                "script": script,
                "weight_class": int(row["weight_class"]),
                "is_italic": bool(row["is_italic"]),
                "source": "index-only",
                "n_samples": len(imgs),
            })
            print(f"  + {row['family']} [{script}] w{row['weight_class']} "
                  f"({len(imgs)} renders)")

    if not vectors:
        raise SystemExit("nothing embedded")
    index.add(np.stack(vectors), meta)
    index.save(run_dir / "index")
    print(f"index now {len(index.rows)} prototypes / "
          f"{len(index.families)} families")


if __name__ == "__main__":
    main()
