"""Multi-head font recognition net (plan.md Phase 4).

One timm backbone, four heads:
  - family: N-way softmax (label smoothing in the loss)
  - script: 12-way aux softmax (regularizer + demo output)
  - weight: scalar regression in [0,1] (100–900 OS/2 range; snap-to-bucket
    happens at inference, never in the loss)
  - italic: binary logit (46/723 rows are italic — kept cheap, weight 0.2)

Width head dropped for v1: every corpus font is width_class=5 (normal), the
label would be constant. Revisit if width-instanced VFs (Anek wdth axis) are
added to the corpus.

Backbone bracket (Q10): convnextv2_tiny / tf_efficientnetv2_s /
vit_small_patch14_dinov2 — all take 224² here (timm interpolates DINOv2
pos-embeds from 518 to 224).
"""

from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONES = {
    "convnextv2_tiny": "convnextv2_tiny.fcmae_ft_in22k_in1k",
    "convnextv2_base": "convnextv2_base.fcmae_ft_in22k_in1k",
    "effnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
    "resnet18": "resnet18.a1_in1k",   # cheap floor (Lens datapoint)
    "resnet50": "resnet50.a1_in1k",   # sanity baseline
}

LOSS_WEIGHTS = {"family": 1.0, "script": 0.3, "weight": 1.0, "italic": 0.2}


class SubcenterArcFace(nn.Module):
    """Training-only metric head (v2.1, Phase 10): additive-angular-margin
    loss on the pooled embedding tightens per-family clusters so open-set
    retrieval gets real margins (v1.1 flags only 25% of unseen fonts).

    Sub-centers (K per class) absorb intra-family multi-modality (multiple
    files/weights per family). Lives OUTSIDE FontNet: its weights are saved
    under ck["arcface"], never ck["model"], so inference loaders that do a
    strict load of FontNet remain untouched. Computed in fp32 regardless of
    autocast (bf16 breaks the sqrt/margin trig near cos=±1).
    """

    def __init__(self, dim: int, n_classes: int, k: int = 3,
                 s: float = 30.0, m: float = 0.25) -> None:
        super().__init__()
        self.n_classes, self.k, self.s = n_classes, k, s
        self.weight = nn.Parameter(torch.empty(n_classes * k, dim))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.th = math.cos(math.pi - m)          # past this, θ+m wraps
        self.mm = math.sin(math.pi - m) * m      # hard-example fallback

    def forward(self, feats: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        """Pooled features + class targets -> margin-scaled logits."""
        cos = F.linear(F.normalize(feats.float()),
                       F.normalize(self.weight))
        cos = cos.view(-1, self.n_classes, self.k).max(-1).values
        sin = torch.sqrt((1.0 - cos.pow(2)).clamp(1e-9, 1.0))
        phi = cos * self.cos_m - sin * self.sin_m          # cos(θ+m)
        phi = torch.where(cos > self.th, phi, cos - self.mm)
        one_hot = F.one_hot(target, self.n_classes).to(cos.dtype)
        return self.s * (one_hot * phi + (1.0 - one_hot) * cos)


class FontNet(nn.Module):
    def __init__(self, backbone: str, n_families: int, n_scripts: int = 12,
                 pretrained: bool = True, drop_rate: float = 0.1) -> None:
        super().__init__()
        timm_name = BACKBONES.get(backbone, backbone)
        kwargs = dict(pretrained=pretrained, num_classes=0)  # feature mode
        if "dinov2" in timm_name:
            kwargs["img_size"] = 224
        self.backbone = timm.create_model(timm_name, **kwargs)
        dim = self.backbone.num_features
        self.drop = nn.Dropout(drop_rate)
        self.family = nn.Linear(dim, n_families)
        self.script = nn.Linear(dim, n_scripts)
        self.weight = nn.Linear(dim, 1)
        self.italic = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor,
                return_features: bool = False) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        f = self.drop(feats)
        out = {
            "family": self.family(f),
            "script": self.script(f),
            "weight": self.weight(f).squeeze(-1),
            "italic": self.italic(f).squeeze(-1),
        }
        if return_features:
            out["features"] = feats  # pre-dropout pooled embedding (retrieval)
        return out


def compute_losses(out: dict[str, torch.Tensor], y: dict[str, torch.Tensor],
                   label_smoothing: float = 0.1) -> dict[str, torch.Tensor]:
    """Per-head losses + weighted 'total' (per-head logging is B14).

    Rows with family_idx == -1 are script-only supervision (real photos
    with a known script but no font ground truth, e.g. IndicSTR12):
    family/weight/italic losses are masked; only the script head learns.
    """
    fam_idx = y["family_idx"]
    labeled = fam_idx >= 0
    zero = out["family"].sum() * 0.0  # keeps graph/dtype when batch is all-masked

    def _masked(loss_fn):
        if bool(labeled.all()):
            return loss_fn(slice(None))
        if not bool(labeled.any()):
            return zero
        return loss_fn(labeled)

    losses = {
        "family": _masked(lambda m: F.cross_entropy(
            out["family"][m], fam_idx[m], label_smoothing=label_smoothing)),
        "script": F.cross_entropy(out["script"], y["script_idx"]),
        "weight": _masked(lambda m: F.smooth_l1_loss(
            torch.sigmoid(out["weight"][m]), y["weight"][m])),
        "italic": _masked(lambda m: F.binary_cross_entropy_with_logits(
            out["italic"][m], y["italic"][m])),
    }
    losses["total"] = sum(LOSS_WEIGHTS[k] * losses[k] for k in LOSS_WEIGHTS)
    return losses


@torch.no_grad()
def compute_metrics(out: dict[str, torch.Tensor],
                    y: dict[str, torch.Tensor]) -> dict[str, float]:
    fam_top1 = (out["family"].argmax(1) == y["family_idx"]).float().mean()
    k = min(5, out["family"].shape[1])
    topk = out["family"].topk(k, dim=1).indices
    fam_top5 = (topk == y["family_idx"][:, None]).any(1).float().mean()
    script_top1 = (out["script"].argmax(1) == y["script_idx"]).float().mean()
    # weight MAE in OS/2 units (target span 100–900 -> ×800)
    weight_mae = (torch.sigmoid(out["weight"]) - y["weight"]).abs().mean() * 800
    italic_acc = ((out["italic"] > 0) == (y["italic"] > 0.5)).float().mean()
    return {
        "family_top1": fam_top1.item(),
        "family_top5": fam_top5.item(),
        "script_top1": script_top1.item(),
        "weight_mae": weight_mae.item(),
        "italic_acc": italic_acc.item(),
    }
