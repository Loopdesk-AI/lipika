"""Augmentation stack (plan.md D10) — pure PIL + numpy, torch-free.

Order of operations per sample:
  1. display style (~20%): drop shadow / outline / 3D extrusion built from
     the raw ink mask (v2.1 — poster/banner styles; user report #4)
  2. recolor line(s): text/bg colors with guaranteed contrast, or inversion
  3. compose 1–4 same-font lines onto an oversized canvas (random leading,
     x-jitter, procedural paper/gradient/solid background)
  4. geometric: rotation ±3°, mild perspective, horizontal squeeze/stretch
  5. random 224×224 crop guaranteed to contain ink
  6. photometric/degradation: brightness/contrast, Gaussian noise, blur,
     JPEG round-trip, downscale-upscale

`strength` scales degradation for curriculum or milder val rendering.
"""

from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

SIZE = 224


def _rand_color(rng: random.Random, lo: int = 0, hi: int = 255) -> tuple[int, int, int]:
    return (rng.randint(lo, hi), rng.randint(lo, hi), rng.randint(lo, hi))


def _luma(c: tuple[int, int, int]) -> float:
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def pick_colors(rng: random.Random) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(text, bg) with luma contrast ≥ 60; 50/35/15 dark-on-light /
    light-on-dark / random (v2.3: dark backgrounds moved on-manifold —
    the odia-banner polarity failure; TTA stays as fallback)."""
    for _ in range(20):
        if rng.random() < 0.50:
            text, bg = _rand_color(rng, 0, 110), _rand_color(rng, 160, 255)
        elif rng.random() < 0.7:
            text, bg = _rand_color(rng, 150, 255), _rand_color(rng, 0, 95)
        else:
            text, bg = _rand_color(rng), _rand_color(rng)
        if abs(_luma(text) - _luma(bg)) >= 60:
            return text, bg
    return (20, 20, 20), (240, 240, 240)


def recolor_line(line: Image.Image, text: tuple, bg: tuple) -> Image.Image:
    """Map black-on-white render -> arbitrary colors, keeping AA grays."""
    arr = np.asarray(line.convert("L"), dtype=np.float32)[..., None] / 255.0
    t = np.asarray(text, dtype=np.float32)
    b = np.asarray(bg, dtype=np.float32)
    out = arr * b + (1.0 - arr) * t  # 0=ink -> text color, 255 -> bg
    return Image.fromarray(out.astype(np.uint8))


DISPLAY_STYLE_P = 0.20


def pick_display_style(rng: random.Random,
                       bg: tuple[int, int, int]) -> dict | None:
    """Per-sample display-style plan (same style on every line, D10/v2.1).

    Styles mimic poster/banner typography — the drop-shadow family that
    fooled the v1.1 script head (user report #4). The accent color must
    contrast with the background so the effect survives compositing.
    """
    if rng.random() >= DISPLAY_STYLE_P:
        return None
    kind = rng.choice(["shadow", "outline", "extrude"])
    for _ in range(20):
        accent = _rand_color(rng)
        if abs(_luma(accent) - _luma(bg)) >= 60:
            break
    else:
        accent = (0, 0, 0) if _luma(bg) >= 128 else (255, 255, 255)
    ox = rng.choice([-1, 1]) * rng.uniform(0.06, 0.22)
    oy = rng.choice([-1, 1]) * rng.uniform(0.06, 0.22)
    return {"kind": kind, "accent": accent, "ox": ox, "oy": oy,
            "width": rng.randint(1, 3), "depth": rng.randint(3, 8)}


def apply_display_style(line: Image.Image, text: tuple, bg: tuple,
                        style: dict) -> Image.Image:
    """Build shadow/outline/extrusion from the black-on-white ink mask.

    Works on the alpha (ink) channel so AA edges carry through; offsets are
    scaled by line height (glyph size), padded so the effect never clips.
    """
    a = 1.0 - np.asarray(line.convert("L"), dtype=np.float32) / 255.0
    h = a.shape[0]
    dx, dy = int(round(style["ox"] * h)), int(round(style["oy"] * h))
    pad = max(abs(dx), abs(dy), style["width"] + 1, style["depth"]) + 2
    a = np.pad(a, pad)
    H, W = a.shape

    def shift(m: np.ndarray, sy: int, sx: int) -> np.ndarray:
        out = np.zeros_like(m)
        ys, xs = slice(max(0, sy), H + min(0, sy)), slice(max(0, sx), W + min(0, sx))
        yd, xd = slice(max(0, -sy), H + min(0, -sy)), slice(max(0, -sx), W + min(0, -sx))
        out[ys, xs] = m[yd, xd]
        return out

    if style["kind"] == "shadow":
        under = shift(a, dy, dx)
    elif style["kind"] == "outline":
        w = style["width"]
        under = np.zeros_like(a)
        for sy in range(-w, w + 1):
            for sx in range(-w, w + 1):
                under = np.maximum(under, shift(a, sy, sx))
    else:  # extrude: stacked unit-offset copies -> solid 3D depth
        sy = 1 if dy >= 0 else -1
        sx = 1 if dx >= 0 else -1
        under = np.zeros_like(a)
        step = a
        for _ in range(style["depth"]):
            step = shift(step, sy, sx)
            under = np.maximum(under, step)

    t = np.asarray(text, dtype=np.float32)
    c = np.asarray(style["accent"], dtype=np.float32)
    b = np.asarray(bg, dtype=np.float32)
    out = (b * (1 - under[..., None]) + c * under[..., None])
    out = out * (1 - a[..., None]) + t * a[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def make_background(rng: random.Random, w: int, h: int,
                    bg: tuple[int, int, int]) -> Image.Image:
    kind = rng.random()
    base = Image.new("RGB", (w, h), bg)
    if kind < 0.5:
        return base
    if kind < 0.8:  # paper-ish noise
        noise = rng.randint(4, 14)
        arr = np.asarray(base, dtype=np.int16)
        arr = arr + np.random.default_rng(rng.getrandbits(32)).integers(
            -noise, noise + 1, size=arr.shape, dtype=np.int16)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    # soft vertical/horizontal gradient
    g = np.linspace(rng.uniform(0.82, 1.0), rng.uniform(1.0, 1.14), h if rng.random() < 0.5 else w)
    arr = np.asarray(base, dtype=np.float32)
    arr = arr * (g[:, None, None] if len(g) == h else g[None, :, None])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def compose_canvas(lines: list[Image.Image], rng: random.Random,
                   bg: tuple[int, int, int]) -> Image.Image:
    """Stack same-font lines with random leading onto an oversized canvas."""
    pad = 32
    w = max(SIZE + 2 * pad, max(l.width for l in lines) + 2 * pad)
    total_h = sum(l.height for l in lines)
    leading = [rng.randint(4, 28) for _ in lines]
    h = max(SIZE + 2 * pad, total_h + sum(leading) + 2 * pad)
    canvas = make_background(rng, w, h, bg)
    y = max(pad, (h - total_h - sum(leading)) // 2)
    for line, lead in zip(lines, leading):
        x = rng.randint(pad // 2, max(pad // 2 + 1, w - line.width - pad // 2))
        canvas.paste(line, (x, y))
        y += line.height + lead
    return canvas


def geometric(img: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    bg_probe = img.getpixel((2, 2))
    if rng.random() < 0.7:
        angle = rng.uniform(-3.0, 3.0) * strength
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=bg_probe)
    if rng.random() < 0.5:  # horizontal squeeze/stretch
        f = 1.0 + rng.uniform(-0.15, 0.15) * strength
        img = img.resize((max(SIZE, int(img.width * f)), img.height), Image.BICUBIC)
    if rng.random() < 0.35:  # mild perspective via quad transform
        w, h = img.size
        d = strength * 0.03
        jig = lambda v, span: v + rng.uniform(-d, d) * span
        quad = (jig(0, w), jig(0, h), jig(0, w), h - jig(0, h),
                w - jig(0, w), h - jig(0, h), w - jig(0, w), jig(0, h))
        img = img.transform((w, h), Image.QUAD, quad, resample=Image.BICUBIC,
                            fillcolor=bg_probe)
    return img


def crop_with_ink(img: Image.Image, rng: random.Random,
                  tries: int = 8) -> Image.Image:
    """Random SIZE² crop that actually contains glyph ink (std threshold)."""
    w, h = img.size
    best = None
    for _ in range(tries):
        x = rng.randint(0, max(0, w - SIZE))
        y = rng.randint(0, max(0, h - SIZE))
        crop = img.crop((x, y, x + SIZE, y + SIZE))
        std = float(np.asarray(crop.convert("L"), dtype=np.float32).std())
        if best is None or std > best[0]:
            best = (std, crop)
        if std > 18:
            return crop
    return best[1]


def degrade(img: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    if rng.random() < 0.8:
        img = ImageEnhance.Brightness(img).enhance(1 + rng.uniform(-0.25, 0.25) * strength)
        img = ImageEnhance.Contrast(img).enhance(1 + rng.uniform(-0.3, 0.3) * strength)
    if rng.random() < 0.5:  # gaussian noise
        arr = np.asarray(img, dtype=np.float32)
        arr += np.random.default_rng(rng.getrandbits(32)).normal(
            0, rng.uniform(2, 9) * strength, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.45:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2) * strength))
    if rng.random() < 0.35:  # downscale-upscale (screenshot/low-res effect)
        f = rng.uniform(0.5, 0.85)
        small = img.resize((max(8, int(SIZE * f)),) * 2, Image.BILINEAR)
        img = small.resize((SIZE, SIZE), Image.BILINEAR)
    if rng.random() < 0.6:  # JPEG round-trip
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(35, 95))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


def augment_lines(lines: list[Image.Image], rng: random.Random,
                  strength: float = 1.0) -> np.ndarray:
    """Full pipeline: rendered line images -> SIZE² RGB uint8 array (HWC)."""
    text_c, bg_c = pick_colors(rng)
    style = pick_display_style(rng, bg_c)
    if style is not None:
        colored = [apply_display_style(l, text_c, bg_c, style) for l in lines]
    else:
        colored = [recolor_line(l, text_c, bg_c) for l in lines]
    canvas = compose_canvas(colored, rng, bg_c)
    canvas = geometric(canvas, rng, strength)
    crop = crop_with_ink(canvas, rng)
    crop = degrade(crop, rng, strength)
    return np.array(crop, dtype=np.uint8)  # np.array copies -> writable for torch
