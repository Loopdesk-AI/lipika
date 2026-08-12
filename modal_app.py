"""Modal training app (Phase 5).

One-time data upload (fonts, pools, manifest, val shards -> Volume):
    modal run modal_app.py::upload_data

Single run / backbone bracket:
    modal run modal_app.py::main --backbone convnextv2_tiny --steps 2000
    modal run modal_app.py::bracket --steps 4000
    modal run --detach modal_app.py::main --steps 20000   # full v1

W&B (optional): modal secret create wandb-secret WANDB_API_KEY=<key>
Runs without it just log to stdout (loop.py checks the env var).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

app = modal.App("fontrecog-train")

# Pillow's manylinux wheel bundles libraqm but dlopens system fribidi +
# harfbuzz at import time (plan.md Phase 0 note). PYTHONPATH=/root makes the
# add_local_dir copy of fontrecog importable inside the container.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libfribidi0", "libharfbuzz0b")
    .pip_install(
        "torch>=2.4", "torchvision", "timm>=1.0",
        "pillow>=10.0", "numpy", "pandas>=2.1", "fonttools>=4.50",
        "tqdm", "wandb", "requests>=2.31",
    )
    .env({"PYTHONPATH": "/root"})
    .add_local_dir("src/fontrecog", remote_path="/root/fontrecog")
)

data_vol = modal.Volume.from_name("fontrecog-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("fontrecog-ckpt", create_if_missing=True)

DATA_DIRS = ["fonts", "corpus/pools", "manifest", "val_shards",
             "val_shards_latin", "real_train", "val_shards_v23",
             "val_smallpx", "val_shards_v24", "val_shards_v25",
             "real_indicstr12/train"]


@app.function(
    image=image,
    gpu=os.environ.get("FONTRECOG_GPU", "L4"),  # override per launch, e.g. A100-40GB for base backbones
    cpu=8.0,  # synthesis workers are the bottleneck, not the GPU
    volumes={"/root/data": data_vol, "/root/runs": ckpt_vol},
    secrets=[modal.Secret.from_name("wandb-secret")],
    timeout=12 * 60 * 60,
)
def train_remote(backbone: str = "convnextv2_tiny", steps: int = 20_000,
                 batch_size: int = 96, lr: float = 3e-4, workers: int = 8,
                 eval_every: int = 500, run_name: str = "",
                 strength: float = 1.0, real_frac: float = 0.0,
                 init_from: str = "", latin_val: bool = False,
                 val_root: str = "data/val_shards",
                 patience: int = 8,
                 real_root: str = "data/real_train") -> dict:
    import os

    os.chdir("/root")  # manifest/pool paths are repo-root-relative
    from fontrecog.train.loop import TrainConfig, train

    name = run_name or f"{backbone}-s{steps}"
    cfg = TrainConfig(
        backbone=backbone, steps=steps, batch_size=batch_size, lr=lr,
        workers=workers, eval_every=eval_every, run_name=name,
        strength=strength, out_dir=f"/root/runs/{name}",
        real_root=real_root if real_frac > 0 else "",
        real_frac=real_frac,
        init_from=init_from,
        extra_val=["data/val_shards_latin"] if latin_val else None,
        val_root=val_root,
        early_stop_patience=patience)
    metrics = train(cfg)
    ckpt_vol.commit()  # persist checkpoints (B8)
    print(f"[{name}] final: {metrics}")
    return {"run": name, **metrics}


@app.local_entrypoint()
def upload_data() -> None:
    """Push the local data/ corpus to the fontrecog-data Volume."""
    for d in DATA_DIRS:
        src = Path("data") / d
        assert src.exists(), f"missing {src} — run the Phase 1–3 pipelines"
        print(f"uploading {src} -> fontrecog-data:/{d}")
        subprocess.run(
            ["modal", "volume", "put", "--force", "fontrecog-data",
             str(src), f"/{d}"],
            check=True)
    print("done. verify: modal volume ls fontrecog-data")


@app.local_entrypoint()
def main(backbone: str = "convnextv2_tiny", steps: int = 2_000,
         batch_size: int = 96, lr: float = 3e-4,
         eval_every: int = 500, run_name: str = "",
         real_frac: float = 0.0, init_from: str = "",
         latin_val: bool = False,
         val_root: str = "data/val_shards",
         patience: int = 8) -> None:
    result = train_remote.remote(
        backbone=backbone, steps=steps, batch_size=batch_size, lr=lr,
        eval_every=eval_every, run_name=run_name, real_frac=real_frac,
        init_from=init_from, latin_val=latin_val, val_root=val_root,
        patience=patience)
    print(result)


@app.local_entrypoint()
def bracket(steps: int = 4_000) -> None:
    """Backbone A/B bracket (Q10): three pilot runs in parallel."""
    backbones = ["convnextv2_tiny", "effnetv2_s", "dinov2_vits14"]
    handles = [train_remote.spawn(backbone=b, steps=steps,
                                  run_name=f"bracket-{b}")
               for b in backbones]
    for h in handles:
        print("BRACKET RESULT:", h.get())
