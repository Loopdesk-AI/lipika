"""Synthetic dataset generation: manifest × text pools -> augmented crops."""

from fontrecog.dataset.labels import (
    LabelSpace,
    target_to_weight,
    training_manifest,
    weight_to_target,
    width_to_target,
)
from fontrecog.dataset.pools import TextSampler
from fontrecog.dataset.synthesis import FontSampler

__all__ = [
    "FontSampler",
    "LabelSpace",
    "TextSampler",
    "target_to_weight",
    "training_manifest",
    "weight_to_target",
    "width_to_target",
]
