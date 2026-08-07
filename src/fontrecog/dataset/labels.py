"""Label space for the multi-head model (plan.md D4: persist every mapping).

Heads:
  - family : softmax over N font families (stable sorted order)
  - script : softmax over the 12 script systems (script of the *rendered text*)
  - weight : scalar regression, OS/2 usWeightClass mapped 100–900 -> [0, 1]
  - width  : scalar regression, OS/2 usWidthClass 1–9 -> [0, 1]
  - italic : binary

`label_map.json` is written next to the manifest and must ship with every
checkpoint (inference rebuilds predictions from it).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fontrecog.data.constants import SCRIPT_BLOCKS

SCRIPTS = sorted(SCRIPT_BLOCKS)


def weight_to_target(weight_class: float) -> float:
    return (min(max(weight_class, 100.0), 900.0) - 100.0) / 800.0


def target_to_weight(target: float) -> float:
    return 100.0 + min(max(target, 0.0), 1.0) * 800.0


def width_to_target(width_class: float) -> float:
    return (min(max(width_class, 1.0), 9.0) - 1.0) / 8.0


@dataclass(frozen=True)
class LabelSpace:
    families: tuple[str, ...]
    scripts: tuple[str, ...] = tuple(SCRIPTS)

    @property
    def family_to_idx(self) -> dict[str, int]:
        return {f: i for i, f in enumerate(self.families)}

    @property
    def script_to_idx(self) -> dict[str, int]:
        return {s: i for i, s in enumerate(self.scripts)}

    @classmethod
    def from_manifest(cls, df: pd.DataFrame) -> "LabelSpace":
        return cls(families=tuple(sorted(df["family"].unique())))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"families": list(self.families), "scripts": list(self.scripts)},
            ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: Path) -> "LabelSpace":
        d = json.loads(path.read_text())
        return cls(families=tuple(d["families"]), scripts=tuple(d["scripts"]))


def training_manifest(manifest_path: Path) -> pd.DataFrame:
    """Rows usable for dataset synthesis.

    Excludes parse errors, VF originals (their weight range is covered by the
    static instances) and rows with no verified script.
    """
    df = pd.read_csv(manifest_path).fillna("")
    df = df[df["error"] == ""]
    df = df[~df["is_variable"].astype(bool)]
    df = df[df["verified_scripts"] != ""]
    df = df.reset_index(drop=True)
    return df
