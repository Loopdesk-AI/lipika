"""Near-duplicate family clusters (Phase 8, user bug report #3).

Multi-script typeface series ship one design as per-script families (Tiro
Devanagari Hindi/Marathi/Sanskrit differ only in localized glyph variants;
Noto Sans vs Noto Sans Devanagari share the Latin companion). When sample
text lacks the distinguishing glyphs the model rightly splits confidence
across the series — v1 eval confusions are dominated by exactly these pairs.

Grouping is presentational: raw per-family predictions stay in the response;
`grouped_predictions` sums confidence over each series so "Tiro Devanagari
(3 variants) 0.89" outranks a wrong-looking "Inknut Antiqua 0.37".

Series keys are name prefixes validated against v1 confusion tables
(val + real R1); families outside any series stay singletons.
"""

from __future__ import annotations

# Longest-prefix-wins. Each entry: series display name -> match prefix.
SERIES_PREFIXES = [
    "Noto Sans",       # Noto Sans + Noto Sans <Script> share the design system
    "Noto Serif",
    "Tiro",            # Tiro Devanagari Hindi/Marathi/Sanskrit, Tiro Bangla...
    "Lohit",           # Fedora Lohit series (incl. legacy confusion pairs)
    "Anek",            # 9-script Ek Type series
    "Hind",            # Hind + Hind Siliguri/Guntur/Vadodara/Madurai/...
    "Mukta",           # Mukta + Mahee/Malar/Vaani
    "Baloo",           # Baloo 2 + Baloo Da/Thambi/Chettan/... 2
    "Palanquin",       # Palanquin + Palanquin Dark
    "Jaini",           # Jaini + Jaini Purva
    "Kruti Dev",       # 38 legacy variants of one series
    "Golos Text",
    "Ponnala",
    "Ramaraja",
]


def series_of(family: str) -> str | None:
    """Series display name for a family, or None if singleton."""
    best = None
    for prefix in SERIES_PREFIXES:
        if family == prefix or family.startswith(prefix + " "):
            if best is None or len(prefix) > len(best):
                best = prefix
    return best


def build_clusters(families: list[str] | tuple[str, ...]) -> dict[str, str]:
    """family -> cluster id. Series with a single corpus member collapse to
    singletons (no grouping value)."""
    by_series: dict[str, list[str]] = {}
    for fam in families:
        s = series_of(fam)
        if s:
            by_series.setdefault(s, []).append(fam)
    out = {}
    for fam in families:
        s = series_of(fam)
        out[fam] = s if (s and len(by_series[s]) > 1) else fam
    return out
