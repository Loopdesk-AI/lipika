"""Export a training run to the Hugging Face snapshot layout.

    .venv/bin/python -m fontrecog.infer.export_hf --run runs/v24-convnextv2-tiny \
        --out dist/hf/lipika --version v2.4

Writes model.safetensors (inference weights only — optimizer, scheduler and
the train-time ArcFace head are stripped) + config.json, and copies
label_map.json + index/ next to them. The model card, WOFF2 fonts and the
rewritten asset_urls.csv are added by the repo-build step.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch


def export(run_dir: Path, out_dir: Path, version: str) -> None:
    ck = torch.load(run_dir / "best.pt", map_location="cpu",
                    weights_only=False)
    out_dir.mkdir(parents=True, exist_ok=True)

    from safetensors.torch import save_file
    state = {k: v.contiguous().clone() for k, v in ck["model"].items()}
    save_file(state, out_dir / "model.safetensors",
              metadata={"format": "pt", "version": version})

    cfg = {
        "model_type": "fontnet",
        "backbone": ck["backbone"],
        "n_families": ck["n_families"],
        "n_scripts": ck["n_scripts"],
        "image_size": 224,
        "version": version,
        "run_name": run_dir.name,
        "step": int(ck["step"]),
        "metrics": {k: round(float(v), 4) for k, v in ck["metrics"].items()},
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    shutil.copy2(run_dir / "label_map.json", out_dir / "label_map.json")
    if (run_dir / "index" / "index.npz").exists():
        shutil.copytree(run_dir / "index", out_dir / "index",
                        dirs_exist_ok=True)

    n = sum(v.numel() for v in state.values())
    print(f"exported {run_dir.name} -> {out_dir}  "
          f"({n / 1e6:.1f}M params, {len(state)} tensors)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/v24-convnextv2-tiny"))
    ap.add_argument("--out", type=Path, default=Path("dist/hf/lipika"))
    ap.add_argument("--version", default="v2.4")
    args = ap.parse_args()
    export(args.run, args.out, args.version)


if __name__ == "__main__":
    main()
