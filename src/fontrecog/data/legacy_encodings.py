"""Unicode → legacy font-encoding converters (Tier C, plan.md Phase 2).

Legacy DTP fonts (KrutiDev/DevLys era) are glyph-coded: their cmaps map
Win-1252-ish codepoints straight to Devanagari glyphs, so text must be
converted *before* rendering and shaping must be bypassed (no HarfBuzz).

The KrutiDev-010 substitution table + reordering algorithm are ported from
`manishprajapatidev/hindi-font-converter` (MIT License) — see
`resources/krutidev010_map.json` for attribution. The same encoding is shared
by the whole KrutiDev family and DevLys 010-series.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_RESOURCES = Path(__file__).parent / "resources"

#: manifest `encoding` values -> converter callables (filled below)
CONVERTERS: dict[str, "callable"] = {}


@lru_cache(maxsize=1)
def _kd_map() -> dict:
    return json.loads((_RESOURCES / "krutidev010_map.json").read_text())


def unicode_to_krutidev010(text: str) -> str:
    """Convert Unicode Devanagari to KrutiDev-010 glyph codes."""
    m = _kd_map()
    matras = m["matras_after_reph"]

    for src, dst in m["nukta_precompose"]:
        text = text.replace(src, dst)

    # i-matra: Unicode stores ि after the consonant (cluster); KrutiDev draws
    # it before, as glyph "f". Hop leftwards over halant-joined clusters.
    chars = list(text)
    i = 0
    while i < len(chars):
        if chars[i] == "ि":
            j = i - 1
            while j - 1 >= 1 and chars[j - 1] == "्":
                j -= 2
            del chars[i]
            chars.insert(max(j, 0), "f")
        i += 1
    text = "".join(chars)

    # reph: र् + syllable renders as syllable + "Z" mark in KrutiDev.
    text += "  "
    while (pos := text.find("र्")) > -1 and pos < len(text) - 2:
        end = pos + 2
        while end + 1 < len(text) and text[end + 1] in matras:
            end += 1
        syllable = text[pos + 2 : end + 1]
        if not syllable.strip():
            break
        text = text.replace("र्" + syllable, syllable + "Z", 1)
    text = text[:-2]

    for src, dst in m["table"]:
        text = text.replace(src, dst)
    return text


CONVERTERS["krutidev010"] = unicode_to_krutidev010


def encoding_glyph_chars(encoding: str) -> set[str]:
    """Non-space glyph codes an encoding's converter can emit (cmap check)."""
    if encoding == "krutidev010":
        m = _kd_map()
        chars = set("".join(dst for _, dst in m["table"])) | set("fZ")
        return {c for c in chars if not c.isspace()}
    raise ValueError(f"unknown legacy encoding {encoding!r}")


def convert(text: str, encoding: str) -> str:
    """Route text through the converter for a manifest `encoding` value."""
    if encoding in ("", "unicode"):
        return text
    try:
        return CONVERTERS[encoding](text)
    except KeyError:
        raise ValueError(f"no converter registered for encoding {encoding!r}")
