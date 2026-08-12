"""Full training loop (Phase 5) — device-agnostic, called locally or on Modal.

- AMP (bf16 on CUDA), cosine LR + linear warmup, grad clip
- eval on the pre-generated val shards (fixed images -> comparable runs)
- checkpoints: last.pt every eval, best.pt on val family top-1, plus
  label_map.json next to them (B7); resume from last.pt
- W&B logging iff WANDB_API_KEY is set (Q11); early stop on val top-1
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from fontrecog.dataset.torch_dataset import SynthDataset
from fontrecog.model.net import (FontNet, SubcenterArcFace, compute_losses,
                                 compute_metrics)


@dataclass
class TrainConfig:
    backbone: str = "convnextv2_tiny"
    steps: int = 20_000
    batch_size: int = 96
    lr: float = 3e-4
    weight_decay: float = 0.02
    warmup_steps: int = 500
    workers: int = 8
    eval_every: int = 500
    val_batch: int = 128
    early_stop_patience: int = 8  # evals without val top-1 improvement
    out_dir: str = "runs/v1"
    seed: int = 1234
    strength: float = 1.0
    run_name: str = ""
    families: list[str] | None = None  # pilot subsets
    real_root: str = ""    # pre-generated Chrome crops (build_real_train)
    real_frac: float = 0.0  # fraction of train batches drawn from real_root
    init_from: str = ""    # warm-start checkpoint (v1 best.pt); heads with
                           # shape changes (13-way script) re-init randomly
    extra_val: list[str] | None = None  # extra val roots (latin shards)
    val_root: str = "data/val_shards"   # main val root (v2.3: val_shards_v23)
    # v2.1 metric learning (Phase 10): sub-center ArcFace on the embedding.
    # weight 0 disables; the head is training-only (saved as ck["arcface"]).
    arcface_weight: float = 0.5
    arcface_k: int = 3
    arcface_m: float = 0.25


class ValShards(Dataset):
    """Map-style dataset over val-shard roots (PNGs + labels.csv).

    Indices are remapped through the run's LabelSpace so pilot runs with a
    families= subset (smaller head) still evaluate correctly. Multiple roots
    concatenate (v1.1: core 12-script shards + latin top-up shards).
    """

    def __init__(self, space, roots: list[str | Path] | None = None) -> None:
        self.fam_to_idx = space.family_to_idx
        self.script_to_idx = space.script_to_idx
        self.rows: list[tuple[Path, dict]] = []
        for root in [Path(r) for r in (roots or ["data/val_shards"])]:
            with open(root / "labels.csv") as fh:
                self.rows += [
                    (root, r) for r in csv.DictReader(fh)
                    if r["family"] in self.fam_to_idx
                    and r["script"] in self.script_to_idx]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        root, r = self.rows[i]
        img = np.array(Image.open(root / "images" / r["image"]))
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        y = {
            "family_idx": torch.tensor(self.fam_to_idx[r["family"]], dtype=torch.long),
            "script_idx": torch.tensor(self.script_to_idx[r["script"]], dtype=torch.long),
            "weight": torch.tensor(float(r["weight"]), dtype=torch.float32),
            "italic": torch.tensor(float(r["italic"]), dtype=torch.float32),
        }
        return x, y


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cosine_warmup(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return step / max(1, cfg.warmup_steps)
    t = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


@torch.no_grad()
def evaluate(model: FontNet, loader: DataLoader, device) -> dict[str, float]:
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        out = model(x.to(device, non_blocking=True))
        outs.append({k: v.float().cpu() for k, v in out.items()})
        ys.append(y)
    o = {k: torch.cat([b[k] for b in outs]) for k in outs[0]}
    y = {k: torch.cat([b[k] for b in ys]) for k in ys[0]}
    m = compute_metrics(o, y)
    losses = compute_losses(o, y)
    m["val_loss"] = float(losses["total"])
    return m


def train(cfg: TrainConfig) -> dict[str, float]:
    device = pick_device()
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = SynthDataset("train", strength=cfg.strength, base_seed=cfg.seed,
                      families=cfg.families,
                      real_root=cfg.real_root or None,
                      real_frac=cfg.real_frac)
    space = ds.label_space
    space.save(out_dir / "label_map.json")
    n_families = len(space.families)
    print(f"[train] {n_families} families | device={device} | "
          f"backbone={cfg.backbone} | steps={cfg.steps}")

    train_loader = DataLoader(
        ds, batch_size=cfg.batch_size, num_workers=cfg.workers,
        persistent_workers=cfg.workers > 0, pin_memory=device.type == "cuda",
        prefetch_factor=4 if cfg.workers else None)
    val_roots = [cfg.val_root] + list(cfg.extra_val or [])
    val_loader = DataLoader(
        ValShards(space, val_roots), batch_size=cfg.val_batch,
        num_workers=min(4, cfg.workers), pin_memory=device.type == "cuda")
    print(f"[train] val set: {len(val_loader.dataset)} fixed crops")

    model = FontNet(cfg.backbone, n_families=n_families,
                    n_scripts=len(space.scripts)).to(device)
    arc = None
    if cfg.arcface_weight > 0:
        arc = SubcenterArcFace(model.backbone.num_features, n_families,
                               k=cfg.arcface_k, m=cfg.arcface_m).to(device)
        print(f"[train] arcface: k={cfg.arcface_k} m={cfg.arcface_m} "
              f"weight={cfg.arcface_weight}")
    params = list(model.parameters()) + (list(arc.parameters()) if arc else [])
    opt = torch.optim.AdamW(params, lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_warmup(s, cfg))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    start_step, best_top1, evals_since_best = 0, 0.0, 0
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if arc is not None and ck.get("arcface"):
            arc.load_state_dict(ck["arcface"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_step, best_top1 = ck["step"], ck.get("best_top1", 0.0)
        print(f"[train] resumed from step {start_step} (best {best_top1:.3f})")
    elif cfg.init_from:
        ck = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        state = ck["model"]
        own = model.state_dict()
        drop = [k for k, v in state.items()
                if k not in own or own[k].shape != v.shape]
        for k in drop:
            del state[k]
        model.load_state_dict(state, strict=False)
        print(f"[train] warm-start from {cfg.init_from} "
              f"(step {ck.get('step', '?')}, {len(drop)} head tensors re-init)")

    wandb = None
    if os.environ.get("WANDB_API_KEY"):
        import wandb as _wandb
        wandb = _wandb
        wandb.init(project="fontrecog", name=cfg.run_name or None,
                   config=asdict(cfg), resume="allow",
                   id=cfg.run_name or None)

    it = iter(train_loader)
    t0 = time.perf_counter()
    seen = 0
    for step in range(start_step + 1, cfg.steps + 1):
        x, y = next(it)
        x = x.to(device, non_blocking=True)
        y = {k: v.to(device, non_blocking=True) for k, v in y.items()}
        model.train()
        if arc is not None:
            arc.train()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(x, return_features=True)
            losses = compute_losses(out, y)
        if arc is not None:
            # fp32 island: margin trig is unstable in bf16 near cos=±1.
            # Script-only rows (family_idx -1) carry no family identity.
            lab = y["family_idx"] >= 0
            if bool(lab.any()):
                with torch.autocast(device.type, enabled=False):
                    arc_logits = arc(out["features"][lab],
                                     y["family_idx"][lab])
                    losses["arcface"] = torch.nn.functional.cross_entropy(
                        arc_logits, y["family_idx"][lab])
                losses["total"] = (losses["total"]
                                   + cfg.arcface_weight * losses["arcface"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        seen += x.shape[0]

        if step % 50 == 0 and wandb:
            wandb.log({f"train/{k}": float(v) for k, v in losses.items()}
                      | {"lr": sched.get_last_lr()[0]}, step=step)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            ips = seen / (time.perf_counter() - t0)
            m = evaluate(model, val_loader, device)
            print(f"step {step:6d} | {ips:5.0f} img/s | loss {losses['total']:.3f} | "
                  f"VAL top1 {m['family_top1']:.4f} top5 {m['family_top5']:.4f} "
                  f"script {m['script_top1']:.4f} wMAE {m['weight_mae']:.0f} "
                  f"italic {m['italic_acc']:.3f}")
            if wandb:
                wandb.log({f"val/{k}": v for k, v in m.items()}, step=step)

            ck = {"model": model.state_dict(), "opt": opt.state_dict(),
                  "sched": sched.state_dict(), "step": step,
                  "best_top1": best_top1, "config": asdict(cfg),
                  "backbone": cfg.backbone, "n_families": n_families,
                  "n_scripts": len(space.scripts),
                  "arcface": arc.state_dict() if arc else None}
            torch.save(ck, last_path)
            if m["family_top1"] > best_top1:
                best_top1, evals_since_best = m["family_top1"], 0
                torch.save(ck | {"metrics": m}, best_path)
            else:
                evals_since_best += 1
                if evals_since_best >= cfg.early_stop_patience:
                    print(f"[train] early stop at {step} (best {best_top1:.4f})")
                    break
            t0, seen = time.perf_counter(), 0

    final = evaluate(model, val_loader, device)
    (out_dir / "final_metrics.json").write_text(json.dumps(
        final | {"best_top1": best_top1}, indent=2))
    if wandb:
        wandb.finish()
    return final
