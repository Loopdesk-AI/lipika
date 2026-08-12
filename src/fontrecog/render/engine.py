"""Phase 2: complex-text rendering engine (Pillow + RAQM/HarfBuzz).

Hard requirements enforced here (plan.md D1/B10/B11):
  - refuse to run without RAQM (Indic shaping breaks silently otherwise)
  - per-(font,text) character coverage check against the font cmap
  - oversized canvas -> crop to ink bbox, so matras/stacks never clip
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont, features

# Characters allowed to be absent from a font's cmap (shaping controls etc.).
_IGNORABLE = {0x200C, 0x200D, 0x20, 0x00A0, 0x25CC}

# FreeType TrueType-interpreter faults caused by broken hinting bytecode
# (e.g. Kumar One). Retried once with a dehinted copy of the font.
_HINT_FAULTS = ("execution context too long", "invalid opcode", "stack overflow")
_DEHINT_DIR = Path("data/fonts/_dehinted")


class RaqmUnavailableError(RuntimeError):
    pass


def ensure_raqm() -> None:
    if not features.check("raqm"):
        raise RaqmUnavailableError(
            "Pillow lacks RAQM support; Indic text would render corrupted. "
            "Install system libfribidi (Linux: apt install libfribidi0)."
        )


@lru_cache(maxsize=512)
def _cmap_codepoints(font_path: str) -> frozenset[int]:
    font = TTFont(font_path, lazy=True, fontNumber=0)
    try:
        return frozenset(font.getBestCmap().keys())
    except Exception:
        return frozenset()
    finally:
        font.close()


def missing_chars(font_path: str | Path, text: str) -> list[str]:
    cps = _cmap_codepoints(str(font_path))
    return [
        ch for ch in text
        if ord(ch) not in cps and ord(ch) not in _IGNORABLE
    ]


@lru_cache(maxsize=256)
def _load_font(font_path: str, px: int, layout: str = "raqm") -> ImageFont.FreeTypeFont:
    engine = ImageFont.Layout.BASIC if layout == "basic" else ImageFont.Layout.RAQM
    return ImageFont.truetype(font_path, size=px, layout_engine=engine)


@lru_cache(maxsize=64)
def _dehinted_copy(font_path: str) -> str:
    """Strip TrueType hinting into a cached copy (Pillow can't disable hinting)."""
    tag = hashlib.sha1(font_path.encode()).hexdigest()[:12]
    out = _DEHINT_DIR / f"{tag}_{Path(font_path).name}"
    if not out.exists():
        _DEHINT_DIR.mkdir(parents=True, exist_ok=True)
        font = TTFont(font_path, fontNumber=0)
        if "glyf" in font:
            glyf = font["glyf"]
            for name in glyf.keys():
                glyf[name].trim(remove_hinting=True)
        for table in ("fpgm", "prep", "cvt ", "hdmx", "LTSH", "VDMX"):
            if table in font:
                del font[table]
        font.save(str(out))
    return str(out)


@lru_cache(maxsize=64)
def _space_patched_copy(font_path: str) -> str:
    """Add an empty U+0020 glyph to a spaceless glyf font (cached copy).

    Some display fonts (e.g. UniOl) omit the space glyph entirely; HarfBuzz
    then renders .notdef tofu between words, which would train the model on
    an artifact real text stacks never show (they fall back across fonts).
    """
    tag = hashlib.sha1(font_path.encode()).hexdigest()[:12]
    out = _DEHINT_DIR / f"sp_{tag}_{Path(font_path).name}"
    if not out.exists():
        _DEHINT_DIR.mkdir(parents=True, exist_ok=True)
        from fontTools.ttLib.tables._g_l_y_f import Glyph

        font = TTFont(font_path, fontNumber=0)
        if "glyf" not in font:
            return font_path  # CFF outlines: leave untouched
        glyph_name = "space"
        order = font.getGlyphOrder()
        if glyph_name not in order:
            font.setGlyphOrder(list(order) + [glyph_name])
            font["glyf"][glyph_name] = Glyph()
            font["hmtx"][glyph_name] = (font["head"].unitsPerEm // 4, 0)
            if "maxp" in font:
                font["maxp"].numGlyphs = len(font.getGlyphOrder())
        for table in font["cmap"].tables:
            if table.isUnicode():
                table.cmap[0x20] = glyph_name
        font.save(str(out))
    return str(out)


def _needs_space_patch(font_path: str, text: str) -> bool:
    if " " not in text:
        return False
    cps = _cmap_codepoints(font_path)
    return bool(cps) and 0x20 not in cps


def render_line(
    font_path: str | Path,
    text: str,
    px: int = 64,
    fg: tuple[int, int, int] = (0, 0, 0),
    bg: tuple[int, int, int] = (255, 255, 255),
    pad: int = 12,
    direction: str | None = None,
    strict_coverage: bool = True,
    layout: str = "raqm",
) -> Image.Image:
    """Render one shaped text line, cropped to ink bbox plus `pad`.

    `layout="basic"` bypasses HarfBuzz for legacy glyph-coded fonts (Tier C):
    their text is pre-converted to raw glyph codes and must not be shaped.
    """
    ensure_raqm()
    font_path = str(font_path)
    if strict_coverage:
        missing = missing_chars(font_path, text)
        if missing:
            raise ValueError(f"font lacks {missing!r} for text {text!r}")
    if layout != "basic" and _needs_space_patch(font_path, text):
        font_path = _space_patched_copy(font_path)

    try:
        return _render(font_path, text, px, fg, bg, pad, direction, layout)
    except OSError as exc:
        if not any(fault in str(exc).lower() for fault in _HINT_FAULTS):
            raise
        return _render(_dehinted_copy(font_path), text, px, fg, bg, pad, direction, layout)


def _render(
    font_path: str,
    text: str,
    px: int,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int],
    pad: int,
    direction: str | None,
    layout: str = "raqm",
) -> Image.Image:
    font = _load_font(font_path, px, layout)
    probe = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    left, top, right, bottom = probe.textbbox(
        (0, 0), text, font=font, direction=direction
    )
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise ValueError(f"empty render for {text!r} with {font_path}")

    # Oversized canvas then exact placement — tall stacks can exceed the
    # nominal em box in Indic scripts (B10).
    img = Image.new("RGB", (width + 2 * pad, height + 2 * pad), bg)
    draw = ImageDraw.Draw(img)
    draw.text((pad - left, pad - top), text, font=font, fill=fg, direction=direction)
    return img
