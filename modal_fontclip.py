"""Modal launcher for fontclip-indic CLIP+LoRA training (P2).

Usage:
  modal run -d modal_fontclip.py --run-name fc-v0-smoke --steps 200
  modal run -d modal_fontclip.py --run-name fc-v1 --steps 4000 --gpu H100
"""

from __future__ import annotations

import os

import modal

app = modal.App("fontclip-train")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libfribidi0", "libharfbuzz0b")
    .pip_install(
        "torch>=2.4", "torchvision", "transformers==4.49.0",
        "peft>=0.14", "pillow>=10.0", "numpy", "pandas>=2.1",
        "fonttools>=4.50", "wandb", "tqdm", "requests>=2.31",
    )
    .env({"PYTHONPATH": "/root", "HF_HOME": "/root/hf"})
    .add_local_dir("src/fontrecog", remote_path="/root/fontrecog")
)

data_vol = modal.Volume.from_name("fontrecog-data")
ckpt_vol = modal.Volume.from_name("fontrecog-ckpt")
hf_vol = modal.Volume.from_name("fontclip-hf-cache")


@app.function(
    image=image,
    gpu=os.environ.get("FONTCLIP_GPU", "A100-80GB"),
    cpu=12.0,  # on-the-fly rendering workers
    memory=49152,
    volumes={"/root/data": data_vol, "/root/runs": ckpt_vol,
             "/root/hf": hf_vol},
    secrets=[modal.Secret.from_name("wandb-secret")],
    timeout=12 * 60 * 60,
)
def train_remote(run_name: str, steps: int = 4000, batch_size: int = 256,
                 lr: float = 1e-4, lora_r: int = 8, lora_layers: int = 6,
                 model_id: str = "openai/clip-vit-large-patch14",
                 repeat: int = 4, eval_every: int = 250,
                 warmup: int = 500, xscript_w: float = 0.5,
                 rank_w: float = 0.5) -> dict:
    import os
    import tarfile
    from pathlib import Path

    os.chdir("/root")  # font paths in records.json are repo-root-relative
    val_dir = Path("/root/data/fontclip/val")
    if not (val_dir / "val.jsonl").exists():
        with tarfile.open("/root/data/fontclip/val.tgz") as tf:
            tf.extractall("/root/data/fontclip")

    from fontrecog.fontclip.train_clip import ClipCfg, train

    cfg = ClipCfg(
        model_id=model_id,
        records="/root/data/fontclip/records.json",
        val_dir=str(val_dir),
        out_dir=f"/root/runs/fontclip/{run_name}",
        run_name=run_name, steps=steps, batch_size=batch_size, lr=lr,
        warmup=warmup, lora_r=lora_r, lora_layers=lora_layers,
        repeat=repeat, eval_every=eval_every, xscript_w=xscript_w,
        rank_w=rank_w,
        workers=10)
    res = train(cfg)
    ckpt_vol.commit()
    print(f"[{run_name}] {res}")
    return res


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8.0,
    volumes={"/root/data": data_vol, "/root/runs": ckpt_vol,
             "/root/hf": hf_vol},
    timeout=2 * 60 * 60,
)
def eval_remote(run_name: str = "", which: str = "best") -> dict:
    """Run P3 gates; empty run_name = zero-shot baseline."""
    import json
    import os
    from pathlib import Path

    os.chdir("/root")
    from fontrecog.fontclip.eval_gates import evaluate

    ckpt = f"/root/runs/fontclip/{run_name}/{which}" if run_name else None
    rep = evaluate(
        ckpt, "openai/clip-vit-large-patch14",
        Path("data/manifest/fonts_manifest.csv"),
        Path("data/fontclip/attributes.json"),
        Path("data/fontclip/records.json"),
        Path("data/fontclip/eval_queries_frozen.json"))
    tag = run_name or "zeroshot"
    out = Path(f"/root/runs/fontclip/gates_{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    ckpt_vol.commit()
    slim = {k: v for k, v in rep.items() if k != "G1_per_query"}
    print(json.dumps(slim, indent=1))
    return slim


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8.0,
    volumes={"/root/data": data_vol, "/root/runs": ckpt_vol,
             "/root/hf": hf_vol},
    timeout=60 * 60,
)
def index_remote(run_name: str, which: str = "best") -> str:
    """Build the family embedding index npz from a trained adapter."""
    import os
    from pathlib import Path

    os.chdir("/root")
    from fontrecog.fontclip.search import build_index

    out = Path(f"/root/runs/fontclip/{run_name}/index.npz")
    build_index(
        f"/root/runs/fontclip/{run_name}/{which}",
        "openai/clip-vit-large-patch14",
        Path("data/fontclip/records.json"),
        Path("data/fontclip/attributes.json"), out)
    ckpt_vol.commit()
    return str(out)


@app.local_entrypoint()
def index(run_name: str, which: str = "best"):
    print(index_remote.remote(run_name=run_name, which=which))


@app.local_entrypoint()
def gates(run_name: str = "", which: str = "best"):
    print(eval_remote.remote(run_name=run_name, which=which))


@app.local_entrypoint()
def main(run_name: str = "fc-dev", steps: int = 4000,
         batch_size: int = 256, lr: float = 1e-4, lora_r: int = 8,
         lora_layers: int = 6,
         model_id: str = "openai/clip-vit-large-patch14",
         repeat: int = 4, eval_every: int = 250, warmup: int = 500,
         xscript_w: float = 0.5, rank_w: float = 0.5):
    print(train_remote.remote(
        run_name=run_name, steps=steps, batch_size=batch_size, lr=lr,
        lora_r=lora_r, lora_layers=lora_layers, model_id=model_id,
        repeat=repeat, eval_every=eval_every, warmup=warmup,
        xscript_w=xscript_w, rank_w=rank_w))
