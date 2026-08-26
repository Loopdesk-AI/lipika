"""P2 fontclip-indic trainer: CLIP ViT-L/14 + LoRA on Indic font renders.

Fine-tunes a pretrained CLIP with symmetric InfoNCE on (font render,
attribute prompt) pairs from FontClipDataset. Adapters: LoRA r=8 on
q_proj/v_proj of the last N blocks of BOTH towers (peft can target HF
CLIP's split projections; open_clip's fused in_proj cannot be adapted
cleanly — hence transformers.CLIPModel).

Zero-shot baseline metrics are logged at step 0 with adapters disabled,
so every run carries its own reference. Val = fixed pre-rendered set
(238 images, 30 held-out families): contrastive loss + in-set retrieval.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ClipCfg:
    model_id: str = "openai/clip-vit-large-patch14"
    records: str = "data/fontclip/records.json"
    val_dir: str = "data/fontclip/val"
    out_dir: str = "runs/fontclip/dev"
    run_name: str = "dev"
    steps: int = 4000
    batch_size: int = 256
    lr: float = 1e-4
    warmup: int = 500
    weight_decay: float = 0.01
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_layers: int = 6          # last N blocks per tower
    repeat: int = 4               # dataset epoch multiplier
    workers: int = 12
    eval_every: int = 250
    grad_ckpt: bool = True
    xscript_w: float = 0.5        # hinged same-family pair loss weight
    xscript_margin: float = 0.9   # satiates at cos >= margin (aux-loss law)
    rank_w: float = 0.5           # hinged attr-ranking loss weight
    rank_margin: float = 0.1      # required sim gap for 25+ gold gap
    rank_gap: int = 25            # min gold-score gap to form a pair
    rank_attrs: int = 8           # attrs sampled per step
    seed: int = 42
    wandb_project: str = "fontclip-indic"
    tags: list[str] = field(default_factory=list)


def _target_modules(model, layers: int) -> list[str]:
    """q/v projections of the last `layers` blocks of both towers."""
    n_txt = len(model.text_model.encoder.layers)
    n_vis = len(model.vision_model.encoder.layers)
    mods = []
    for i in range(n_txt - layers, n_txt):
        mods += [f"text_model.encoder.layers.{i}.self_attn.q_proj",
                 f"text_model.encoder.layers.{i}.self_attn.v_proj"]
    for i in range(n_vis - layers, n_vis):
        mods += [f"vision_model.encoder.layers.{i}.self_attn.q_proj",
                 f"vision_model.encoder.layers.{i}.self_attn.v_proj"]
    return mods


def _collate(batch):
    import torch
    imgs = torch.stack([b[0] for b in batch])
    return imgs, [b[1] for b in batch], [b[2] for b in batch], \
        [b[3] for b in batch]


class _Val:
    """Fixed val set: images pre-rendered, prompts from val.jsonl."""

    def __init__(self, val_dir: Path, device):
        import torch
        import torchvision.transforms as T
        from PIL import Image as PILImage

        tf = T.Compose([
            T.Resize(224), T.CenterCrop(224), T.ToTensor(),
            T.Normalize((0.48145466, 0.4578275, 0.40821073),
                        (0.26862954, 0.26130258, 0.27577711))])
        self.rows = [json.loads(l) for l in
                     (val_dir / "val.jsonl").read_text().splitlines() if l]
        self.imgs = torch.stack(
            [tf(PILImage.open(val_dir / r["image"]).convert("RGB"))
             for r in self.rows]).to(device)
        self.prompts = [r["prompt"] for r in self.rows]
        self.families = [r["family"] for r in self.rows]

    def run(self, model, tokenizer, device) -> dict:
        import torch
        import torch.nn.functional as F

        model.eval()
        ie, te = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(self.rows), 64):
                ie.append(model.get_image_features(
                    pixel_values=self.imgs[i:i + 64]))
                tok = tokenizer(self.prompts[i:i + 64], padding=True,
                                truncation=True, max_length=77,
                                return_tensors="pt").to(device)
                te.append(model.get_text_features(**tok))
        img = F.normalize(torch.cat(ie).float(), dim=-1)
        txt = F.normalize(torch.cat(te).float(), dim=-1)
        sim = txt @ img.T          # text -> image retrieval
        n = sim.shape[0]
        labels = torch.arange(n, device=sim.device)
        # same-family hits count as correct (multiple renders per family)
        fam = self.families
        ranks = sim.argsort(dim=1, descending=True)
        r1 = sum(fam[ranks[i, 0].item()] == fam[i] for i in range(n)) / n
        r5 = sum(any(fam[j.item()] == fam[i] for j in ranks[i, :5])
                 for i in range(n)) / n
        scale = 100.0
        loss = (torch.nn.functional.cross_entropy(sim * scale, labels)
                + torch.nn.functional.cross_entropy(sim.T * scale, labels)
                ).item() / 2
        model.train()
        return {"val/loss": loss, "val/t2i_r1": r1, "val/t2i_r5": r5}


def train(cfg: ClipCfg) -> dict:
    import torch
    import torch.nn.functional as F
    import wandb
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import CLIPModel, CLIPTokenizerFast

    from fontrecog.fontclip.data import FontClipDataset, attr_probe

    torch.manual_seed(cfg.seed)
    device = "cuda"
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model = CLIPModel.from_pretrained(cfg.model_id, torch_dtype=torch.float32)
    tokenizer = CLIPTokenizerFast.from_pretrained(cfg.model_id)
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                      lora_dropout=cfg.lora_dropout, bias="none",
                      target_modules=_target_modules(model, cfg.lora_layers))
    model = get_peft_model(model, lora)
    if cfg.grad_ckpt:
        # after peft wrap: CLIPModel has no get_input_embeddings, so peft's
        # auto enable_input_require_grads hook must not fire
        model.base_model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    model.print_trainable_parameters()
    logit_scale = model.base_model.model.logit_scale  # frozen at pretrained

    data = json.loads(Path(cfg.records).read_text())
    ds = FontClipDataset(data["train"], repeat=cfg.repeat, train=True)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                    num_workers=cfg.workers, collate_fn=_collate,
                    persistent_workers=cfg.workers > 0, drop_last=True,
                    prefetch_factor=4 if cfg.workers else None)
    val = _Val(Path(cfg.val_dir), device)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr,
                            weight_decay=cfg.weight_decay)

    def lr_at(step: int) -> float:
        if step < cfg.warmup:
            return cfg.lr * step / max(1, cfg.warmup)
        t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return 1e-6 + (cfg.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * t))

    wandb.init(project=cfg.wandb_project, name=cfg.run_name,
               config=vars(cfg), tags=cfg.tags or None)

    # zero-shot reference with adapters off
    with model.disable_adapter():
        zs = val.run(model, tokenizer, device)
    print(f"zero-shot: {zs}")
    wandb.log({f"zs/{k.split('/')[1]}": v for k, v in zs.items()}, step=0)

    best = {"val/loss": float("inf")}
    vocab_attrs = sorted(
        {a for r in data["train"][:50] for a in r["attrs"]})
    probe_tok = {a: tokenizer([attr_probe(a)], return_tensors="pt"
                              ).to(device) for a in vocab_attrs}
    rng_rank = torch.Generator().manual_seed(cfg.seed)
    step, t0 = 0, time.time()
    it = iter(dl)
    while step < cfg.steps:
        try:
            imgs, prompts, _fams, _attrs = next(it)
        except StopIteration:
            it = iter(dl)
            continue
        step += 1
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        imgs = imgs.to(device, non_blocking=True)
        tok = tokenizer(prompts, padding=True, truncation=True,
                        max_length=77, return_tensors="pt").to(device)
        fam_ids = torch.tensor(
            [hash(f) % (2 ** 31) for f in _fams], device=device)
        same_fam = fam_ids[:, None] == fam_ids[None, :]
        off_diag_same = same_fam & ~torch.eye(
            len(_fams), dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ie = model.get_image_features(pixel_values=imgs)
            te = model.get_text_features(**tok)
            ie = F.normalize(ie, dim=-1)
            te = F.normalize(te, dim=-1)
            logits = logit_scale.exp().clamp(max=100) * te @ ie.T
            # same-family off-diagonal pairs are false negatives -> mask
            logits = logits.masked_fill(off_diag_same, float("-inf"))
            labels = torch.arange(logits.shape[0], device=device)
            loss_c = (F.cross_entropy(logits, labels)
                      + F.cross_entropy(logits.T, labels)) / 2
            # hinged cross-render consistency: same-family image embeddings
            # pulled to cos >= margin, zero gradient beyond (satiating)
            if cfg.xscript_w > 0 and off_diag_same.any():
                cos = (ie @ ie.T)[off_diag_same]
                loss_x = F.relu(cfg.xscript_margin - cos).mean()
            else:
                loss_x = torch.zeros((), device=device)
            # hinged attr-ranking: for a sampled attr, images whose gold
            # scores differ by >= rank_gap must order in sim to the attr
            # probe with margin; zero gradient once ordered (satiating)
            loss_r = torch.zeros((), device=device)
            n_pairs = 0
            ks = torch.randperm(len(vocab_attrs), generator=rng_rank
                                )[:cfg.rank_attrs].tolist()
            for k in ks:
                a = vocab_attrs[k]
                gold = torch.tensor([float(d.get(a, 50)) for d in _attrs],
                                    device=device)
                gap = gold[:, None] - gold[None, :]
                pairs = gap >= cfg.rank_gap
                if not pairs.any():
                    continue
                # detach: fixed text direction, only images reorder —
                # trainable probes let the text tower game the hinge
                # (fc-v4: thin/slanted Spearman collapsed)
                with torch.no_grad():
                    pe = F.normalize(model.get_text_features(
                        **probe_tok[a]), dim=-1)[0]
                s = ie @ pe
                sdiff = s[:, None] - s[None, :]
                loss_r = loss_r + F.relu(
                    cfg.rank_margin - sdiff[pairs]).mean()
                n_pairs += 1
            if n_pairs:
                loss_r = loss_r / n_pairs
            loss = loss_c + cfg.xscript_w * loss_x + cfg.rank_w * loss_r
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 25 == 0:
            ips = 25 * cfg.batch_size / (time.time() - t0)
            t0 = time.time()
            wandb.log({"train/loss": loss.item(),
                       "train/loss_x": float(loss_x),
                       "train/loss_rank": float(loss_r),
                       "train/lr": lr_at(step),
                       "train/imgs_per_s": ips}, step=step)
            print(f"[{step}/{cfg.steps}] loss {loss.item():.4f} "
                  f"({ips:.0f} img/s)")
        if step % cfg.eval_every == 0 or step == cfg.steps:
            m = val.run(model, tokenizer, device)
            wandb.log(m, step=step)
            print(f"[{step}] {m}")
            if m["val/loss"] < best["val/loss"]:
                best = {**m, "step": step}
                model.save_pretrained(str(out / "best"))
            model.save_pretrained(str(out / "last"))
            (out / "state.json").write_text(json.dumps(
                {"step": step, "best": best, "zero_shot": zs,
                 "model_id": cfg.model_id, "cfg": vars(cfg)}, indent=1,
                default=str))

    wandb.summary.update({f"best_{k}": v for k, v in best.items()})
    wandb.finish()
    print(f"done. best: {best}")
    return {"best": best, "zero_shot": zs}
