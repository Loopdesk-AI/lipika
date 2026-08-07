"""Sample synthesis: (font manifest row × text pool) -> augmented crop + labels.

Sampling (v2.1): 50% family-first (family uniform -> file -> script), 50%
script-first (Indic script uniform -> family covering it -> file) — the
family branch keeps every family learnable, the script branch stops
devanagari (the family-richest script) from dominating the script mix.
Coverage misses (pool word contains a char outside the font's cmap) resample
text a few times before falling back to the stress samples.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from fontrecog.data.legacy_encodings import convert
from fontrecog.dataset.augment import augment_lines
from fontrecog.dataset.labels import (
    LabelSpace,
    training_manifest,
    weight_to_target,
    width_to_target,
)
from fontrecog.dataset.pools import TextSampler
from fontrecog.render.engine import render_line
from fontrecog.render.samples import RTL_SCRIPTS, SAMPLES

TEXT_RETRIES = 6

# Cap the latin OOD class share: most fonts carry Latin companions, so a
# uniform script choice would make latin ~40% of samples. 12% keeps the
# rejection class learnable without starving the Indic heads.
LATIN_SHARE = 0.12

# Share of samples drawn script-first (v2.1 per-script balancing).
SCRIPT_FIRST_P = 0.5

# v2.3 real-world augs (Phase 11).
# Small-px branch: render at body-text sizes then LANCZOS-upscale to the
# same ~40px the inference auto-upscale path produces — trains the net on
# the exact artifact distribution (blurry upscaled glyphs) it sees in prod.
SMALL_PX_P = 0.25
SMALL_PX_RANGE = (12, 24)
SMALL_PX_TARGET = (36, 44)
# Letterform augs synthesize display cuts missing from text-face corpora
# (karnan case: fat condensed tamil read as devanagari). Fake-fat dilates
# the ink (weight label bumped to match the visual); condense/expand
# rescales glyph width. Excluded on small-px samples: body text is never
# poster-fat, and compounding would muddy both signals.
FAKE_FAT_P = 0.12
CONDENSE_P = 0.15
CONDENSE_RANGE = (0.6, 1.4)

MANIFEST = Path("data/manifest/fonts_manifest.csv")


def pick_script(scripts: list[str], rng: random.Random,
                force: str | None = None) -> str | None:
    """Script for one sample: uniform over Indic, latin capped at LATIN_SHARE."""
    if force is not None:
        return force if force in scripts else None
    if not scripts:
        return None
    indic = [s for s in scripts if s != "latin"]
    if not indic:
        return rng.choice(scripts)
    script = rng.choice(indic)
    if "latin" in scripts and rng.random() < LATIN_SHARE:
        return "latin"
    return script


def build_sampler(split: str = "train", strength: float = 1.0,
                  manifest_path: Path = MANIFEST,
                  families: list[str] | None = None) -> "FontSampler":
    """Torch-free entry point shared by benchmark/val-gen/torch dataset.

    `families` restricts to a subset (pilot/overfit runs); the LabelSpace is
    rebuilt over that subset so classifier heads shrink accordingly.
    """
    df = training_manifest(manifest_path)
    if families:
        df = df[df["family"].isin(families)].reset_index(drop=True)
    return FontSampler(df=df, labels=LabelSpace.from_manifest(df),
                       texts=TextSampler(), split=split, strength=strength)


@dataclass
class FontSampler:
    df: pd.DataFrame
    labels: LabelSpace
    texts: TextSampler
    split: str = "train"
    strength: float = 1.0
    px_range: tuple[int, int] = (44, 88)
    max_lines: int = 4
    force_script: str | None = None  # val pregeneration of one script
    families: list[str] = field(init=False)
    _by_family: dict[str, pd.DataFrame] = field(init=False)

    def __post_init__(self) -> None:
        pool_scripts = set(self.texts.scripts())
        keep = self.df["verified_scripts"].apply(
            lambda v: bool(set(str(v).split(",")) & pool_scripts))
        self.df = self.df[keep].reset_index(drop=True)
        self._by_family = {f: g for f, g in self.df.groupby("family")}
        self.families = sorted(self._by_family)
        # script -> family -> [df row positions] (script-first branch)
        self._script_fam_rows = {}
        for i, row in self.df.iterrows():
            fam = row["family"]
            for s in set(str(row["verified_scripts"]).split(",")) & pool_scripts:
                self._script_fam_rows.setdefault(s, {}).setdefault(fam, []).append(i)
        self._indic_scripts = sorted(
            s for s in self._script_fam_rows if s != "latin")

    def _render_one_line(self, script: str, row: pd.Series, px: int,
                         rng: random.Random):
        """Sample text and render it; resample on cmap-coverage misses."""
        encoding = str(row["encoding"] or "unicode")
        legacy = encoding != "unicode"
        direction = "rtl" if (script in RTL_SCRIPTS and not legacy) else None
        layout = "basic" if legacy else "raqm"
        for attempt in range(TEXT_RETRIES + 1):
            raw = (self.texts.sample(script, self.split, rng)
                   if attempt < TEXT_RETRIES else rng.choice(SAMPLES[script]))
            try:
                return render_line(row["file"], convert(raw, encoding), px=px,
                                   pad=8, direction=direction, layout=layout)
            except ValueError:
                continue  # missing glyph coverage -> new text
        return None

    def subset_for_row(self, row: pd.Series) -> "FontSampler":
        """Sampler restricted to a single manifest row (val pregeneration)."""
        return FontSampler(
            df=pd.DataFrame([row]), labels=self.labels, texts=self.texts,
            split=self.split, strength=self.strength,
            px_range=self.px_range, max_lines=self.max_lines,
            force_script=self.force_script)

    def _pick_row_script(self, rng: random.Random):
        """One (manifest row, script) draw; None script = retry."""
        if (self.force_script is None and self._indic_scripts
                and rng.random() < SCRIPT_FIRST_P):
            # script-first: uniform over Indic scripts (latin keeps its cap)
            if "latin" in self._script_fam_rows and rng.random() < LATIN_SHARE:
                script = "latin"
            else:
                script = rng.choice(self._indic_scripts)
            fams = self._script_fam_rows[script]
            family = rng.choice(sorted(fams))
            row = self.df.iloc[rng.choice(fams[family])]
            return row, script
        family = rng.choice(self.families)
        group = self._by_family[family]
        row = group.iloc[rng.randrange(len(group))]
        scripts = [s for s in str(row["verified_scripts"]).split(",")
                   if s in self.texts.pools]
        return row, pick_script(scripts, rng, self.force_script)

    def make_sample(self, rng: random.Random) -> tuple[np.ndarray, dict]:
        for _ in range(4):  # font-level retry (rare: all texts miss coverage)
            row, script = self._pick_row_script(rng)
            if script is None:
                continue
            family = row["family"]
            small_px = rng.random() < SMALL_PX_P
            px = (rng.randint(*SMALL_PX_RANGE) if small_px
                  else rng.randint(*self.px_range))

            lines = []
            for _ in range(rng.randint(1, self.max_lines)):
                line = self._render_one_line(script, row, px, rng)
                if line is not None:
                    lines.append(line)
            if not lines:
                continue

            weight_eff = float(row["weight_class"])
            if small_px:
                f = rng.uniform(*SMALL_PX_TARGET) / px
                lines = [l.resize((max(1, round(l.width * f)),
                                   max(1, round(l.height * f))),
                                  Image.LANCZOS) for l in lines]
            else:
                if rng.random() < FAKE_FAT_P:
                    d = rng.randint(1, 2 if px < 64 else 3)
                    lines = [l.filter(ImageFilter.MinFilter(2 * d + 1))
                             for l in lines]
                    weight_eff = min(900.0, weight_eff + 150.0 * d)
                if rng.random() < CONDENSE_P:
                    f = rng.uniform(*CONDENSE_RANGE)
                    lines = [l.resize((max(1, round(l.width * f)), l.height),
                                      Image.LANCZOS) for l in lines]

            img = augment_lines(lines, rng, self.strength)
            labels = {
                "family_idx": self.labels.family_to_idx[family],
                "family": family,
                "script_idx": self.labels.script_to_idx[script],
                "script": script,
                "weight": weight_to_target(weight_eff),
                "width": width_to_target(float(row["width_class"] or 5)),
                "italic": float(bool(row["is_italic"])),
            }
            return img, labels
        raise RuntimeError("font sampling failed 4 consecutive times")
