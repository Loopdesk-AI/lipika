"""Synthetic dataset generation: manifest × text pools -> augmented crops.

``FontSampler``/``TextSampler`` are imported lazily (PEP 562): they pull the
rendering stack (fontTools et al.), which the base ``lipika`` install doesn't
ship — inference only needs ``labels``.
"""

from fontrecog.dataset.labels import (
    LabelSpace,
    target_to_weight,
    training_manifest,
    weight_to_target,
    width_to_target,
)

__all__ = [
    "FontSampler",
    "LabelSpace",
    "TextSampler",
    "target_to_weight",
    "training_manifest",
    "weight_to_target",
    "width_to_target",
]


def __getattr__(name: str):
    if name == "FontSampler":
        from fontrecog.dataset.synthesis import FontSampler
        return FontSampler
    if name == "TextSampler":
        from fontrecog.dataset.pools import TextSampler
        return TextSampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
