"""Inference: image -> top-k families + properties + hosted WOFF2 URLs.

Torch-side: load best.pt + label_map.json, letterbox-pad to 224 (Lens
pattern §5.1 — no aspect distortion), forward, softmax top-k.
Metadata-side: weight snap-to-bucket (Q9) and WOFF2 URL attach from
data/manifest/asset_urls.csv (Lens variant-map pattern; user requirement).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from fontrecog.dataset.labels import LabelSpace, target_to_weight
from fontrecog.index.retrieval import FontIndex
from fontrecog.infer.clusters import build_clusters
from fontrecog.model.net import FontNet

WEIGHT_BUCKETS = [100, 200, 300, 400, 500, 600, 700, 800, 900]

# model scripts -> asset_urls.csv subset names
SCRIPT_TO_SUBSET = {
    "devanagari": "devanagari", "bengali": "bengali", "gurmukhi": "gurmukhi",
    "gujarati": "gujarati", "odia": "oriya", "tamil": "tamil",
    "telugu": "telugu", "kannada": "kannada", "malayalam": "malayalam",
    "ol_chiki": "ol-chiki", "meetei_mayek": "meetei-mayek",
    "perso_arabic": "arabic",
}


def snap_weight(w: float) -> int:
    return min(WEIGHT_BUCKETS, key=lambda b: abs(b - w))


def letterbox(img: Image.Image, size: int = 224,
              fill: int = 255) -> torch.Tensor:
    """Pad to square then resize — no aspect distortion (Lens pattern)."""
    img = img.convert("RGB")
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (fill, fill, fill))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    canvas = canvas.resize((size, size), Image.BICUBIC)
    arr = np.array(canvas, dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def _flatten_alpha(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA", "PA"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.convert("RGBA").getchannel("A"))
        return bg
    return img.convert("RGB")


def ink_bbox(img: Image.Image, thresh: int = 40) -> tuple[int, int, int, int] | None:
    """Bounding box of text ink: pixels deviating from the border color."""
    g = img.convert("L")
    scale = 1.0
    if max(g.size) > 1024:  # bbox precision doesn't need full res
        scale = max(g.size) / 1024
        g = g.resize((max(1, int(g.width / scale)),
                      max(1, int(g.height / scale))), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = int(np.median(border))
    ys, xs = np.nonzero(np.abs(a - bg) > thresh)
    if len(xs) < 20:
        return None
    x0, x1 = int(xs.min() * scale), int((xs.max() + 1) * scale)
    y0, y1 = int(ys.min() * scale), int((ys.max() + 1) * scale)
    return x0, y0, x1, y1


def estimate_line_height(img: Image.Image, thresh: int = 40) -> float | None:
    """Median ink-run height of the horizontal projection profile."""
    g = img.convert("L")
    if max(g.size) > 1024:
        s = max(g.size) / 1024
        g = g.resize((max(1, int(g.width / s)),
                      max(1, int(g.height / s))), Image.BILINEAR)
    else:
        s = 1.0
    a = np.asarray(g, dtype=np.int16)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    ink_rows = (np.abs(a - int(np.median(border))) > thresh).sum(axis=1)
    on = ink_rows > max(2, 0.02 * a.shape[1])
    runs, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append(i - start)
            start = None
    if start is not None:
        runs.append(len(on) - start)
    runs = [r for r in runs if r >= 4]
    if not runs:
        return None
    return float(np.median(runs)) * s


def text_patches(img: Image.Image, max_aspect: float = 3.0,
                 max_patches: int = 8,
                 loose_frac: float = 0.35) -> list[Image.Image]:
    """Crop to the ink region only when text occupies a small fraction of
    the frame (banners/screenshots) — tight crops pass through unchanged
    to stay on the training distribution. Then window the result so
    glyphs land near trained size (44–88 px in a 224 frame): wide
    single lines are sliced by aspect; dense multi-line blocks are tiled
    with square windows ~3.4 line-heights tall."""
    img = _flatten_alpha(img)
    box = ink_bbox(img)
    if box is not None and max(img.size) > 448:
        x0, y0, x1, y1 = box
        frac = ((x1 - x0) * (y1 - y0)) / float(img.width * img.height)
        if frac < loose_frac:
            pad = max(4, int(0.25 * (y1 - y0)))
            img = img.crop((max(0, x0 - pad), max(0, y0 - pad),
                            min(img.width, x1 + pad),
                            min(img.height, y1 + pad)))
    w, h = img.size
    if h == 0 or w == 0:
        return [img]

    # Tiny webfont text (e.g. news body at 1x DPR, lh ~14-16 px) sits far
    # below the trained glyph range and even breaks script detection.
    # Upsample so lines land near ~40 px before any windowing.
    lh0 = estimate_line_height(img)
    if lh0 and lh0 < 24:
        f = min(40.0 / lh0, 4096.0 / max(img.size))
        if f >= 1.3:
            img = img.resize((int(w * f), int(h * f)), Image.LANCZOS)
            w, h = img.size

    # Multi-line blocks: if the fallback path (whole image or aspect
    # windows) would render lines far below trained glyph size, tile
    # square windows scaled to the detected line height instead.
    if max(img.size) > 448:
        lh = estimate_line_height(img)
        # A single text line reads as one ink run ~its own height; matras/
        # shirorekha can split that run so lh comes back near the x-height.
        # Only trust the multi-line tiler when the window is genuinely
        # smaller than the image height (>=2 stacked lines fit).
        if lh and h >= 2.0 * lh * 3.4:
            # letterbox side glyphs would see under the fallback path
            eff_side = (min(w, int(max_aspect * h))
                        if w / h > max_aspect else max(w, h))
            win = int(min(max(lh * 3.4, 100), w, h))
            over_zoom = lh * 224 / win > 96  # tiles beyond trained range
            if lh * 224 / eff_side < 34 and not over_zoom:
                xs = list(range(0, max(w - win, 1), int(win * 0.75))) or [0]
                ys = list(range(0, max(h - win, 1), int(win * 0.75))) or [0]
                cells = [(x, y) for y in ys for x in xs]
                if len(cells) > max_patches:  # spread picks across the grid
                    idx = np.linspace(0, len(cells) - 1, max_patches)
                    cells = [cells[int(i)] for i in idx]
                tiles = [img.crop((x, y, min(x + win, w), min(y + win, h)))
                         for x, y in cells]
                # keep only tiles with enough ink to be informative
                tiles = [t for t in tiles if ink_bbox(t) is not None]
                if tiles:
                    return tiles

    aspect = w / h
    if aspect <= max_aspect:
        return [img]
    win = int(max_aspect * h)
    n = min(max_patches, max(1, int(np.ceil(w / win))))
    if n == 1:
        return [img]
    step = (w - win) / (n - 1)
    return [img.crop((int(i * step), 0, int(i * step) + win, h))
            for i in range(n)]


def _binary_open(m: np.ndarray, it: int = 2) -> np.ndarray:
    """Morphological opening (3x3, `it` erosions then dilations) — removes
    anti-alias halos and thin frame/border strokes, keeps glyph strokes."""
    def _step(a: np.ndarray, op) -> np.ndarray:
        p = np.pad(a, 1, constant_values=(op is np.logical_and))
        n = [p[y:y + a.shape[0], x:x + a.shape[1]]
             for y in range(3) for x in range(3)]
        out = n[0]
        for w in n[1:]:
            out = op(out, w)
        return out
    for _ in range(it):
        m = _step(m, np.logical_and)
    for _ in range(it):
        m = _step(m, np.logical_or)
    return m


def ink_layers(img: Image.Image, max_layers: int = 3,
               min_share: float = 0.08,
               min_ink_frac: float = 0.005) -> list[Image.Image]:
    """Decompose stylized text into per-color ink layers (black-on-white).

    Display styling (offset drop shadows, outlines, multi-color fills)
    doubles every stroke and fools the script head, while each single
    color layer is a clean rendering of the glyphs. K-means over RGB,
    background = cluster nearest the border median.
    """
    rgb = _flatten_alpha(img)
    small = rgb.copy()
    small.thumbnail((256, 256), Image.BILINEAR)
    a = np.asarray(small, dtype=np.float32).reshape(-1, 3)
    rng = np.random.RandomState(0)
    px = a[rng.choice(len(a), min(len(a), 4000), replace=False)]
    k = min(4, len(np.unique(px.astype(np.uint8) // 24, axis=0)))
    if k < 2:
        return []
    cent = px[rng.choice(len(px), k, replace=False)]
    for _ in range(12):
        d = ((px[:, None, :] - cent[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for c in range(k):
            m = lab == c
            if m.any():
                cent[c] = px[m].mean(0)
    arr = np.asarray(rgb, dtype=np.float32)
    d = ((arr[:, :, None, :] - cent[None, None]) ** 2).sum(-1)
    assign = d.argmin(-1)
    border = np.concatenate([assign[0], assign[-1], assign[:, 0],
                             assign[:, -1]])
    bg = np.bincount(border, minlength=k).argmax()
    n_ink = (assign != bg).sum()
    if n_ink == 0:
        return []
    layers = []
    order = np.argsort(-np.bincount(assign.ravel(), minlength=k))
    for c in order:
        if c == bg:
            continue
        share = (assign == c).sum() / n_ink
        if share < min_share:
            continue
        m = _binary_open(assign == c)
        if m.mean() < min_ink_frac:  # AA halos erode to nothing
            continue
        out = np.where(m[:, :, None], 0, 255).astype(np.uint8)
        layers.append(Image.fromarray(np.repeat(out, 3, axis=2)))
        if len(layers) >= max_layers:
            break
    return layers


def _has_shadow_pair(layers: list[Image.Image], min_peak: float = 0.35,
                     min_area_ratio: float = 0.4, max_offset_frac: float = 0.3,
                     size: int = 128) -> bool:
    """True if some layer is (approximately) another layer translated —
    the geometry of a drop shadow. FFT circular cross-correlation of the
    ink masks; the peak is normalized by the smaller mask's area and the
    near-zero-offset disk is excluded (AA/split-color layers of the same
    strokes peak at ~0 offset, real shadows at a visible offset).
    A genuine shadow is a near-copy of the fill, so the two masks must
    have comparable areas and the peak offset must be small; tiny noise
    or background-band layers fail these checks."""
    if len(layers) < 2:
        return False
    masks = []
    for L in layers:
        g = L.convert("L").resize((size, size), Image.BILINEAR)
        masks.append(np.asarray(g) < 128)
    r0 = max(2, int(0.03 * size))
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    dy = np.minimum(yy, size - yy)
    dx = np.minimum(xx, size - xx)
    near_zero = (dy ** 2 + dx ** 2) <= r0 ** 2
    off_dist = np.sqrt(dy ** 2 + dx ** 2)
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            a, b = masks[i].astype(np.float32), masks[j].astype(np.float32)
            areas = (a.sum(), b.sum())
            denom = min(areas)
            if denom < 30 or denom / max(areas) < min_area_ratio:
                continue
            corr = np.fft.irfft2(np.fft.rfft2(a) *
                                 np.conj(np.fft.rfft2(b)), s=a.shape)
            corr[near_zero] = 0.0
            k = np.unravel_index(int(corr.argmax()), corr.shape)
            if off_dist[k] > max_offset_frac * size:
                continue
            if corr[k] / denom >= min_peak:
                return True
    return False


class AssetURLTable:
    """(family, subset, weight, italic) -> hosted WOFF2 URL with fallbacks."""

    def __init__(self, path: str | Path = "data/manifest/asset_urls.csv"):
        self.rows: list[dict] = []
        p = Path(path)
        if p.exists():
            with open(p) as fh:
                self.rows = [r for r in csv.DictReader(fh)
                             if r["woff2_url"] and r["provider"] != "none"]
        self._by_family: dict[str, list[dict]] = {}
        for r in self.rows:
            self._by_family.setdefault(r["family"], []).append(r)

    def lookup(self, family: str, script: str, weight: int,
               italic: bool) -> dict | None:
        cands = self._by_family.get(family)
        if not cands:
            return None
        subset = SCRIPT_TO_SUBSET.get(script, script)
        ital = str(bool(italic))

        def rank(r: dict) -> tuple:
            return (r["subset"] != subset, r["italic"] != ital,
                    abs(int(r["weight"]) - weight))

        best = min(cands, key=rank)
        return {"woff2_url": best["woff2_url"], "provider": best["provider"],
                "hosted_weight": int(best["weight"]),
                "hosted_subset": best["subset"]}


class Predictor:
    def __init__(self, ckpt_path: str | Path, label_map: str | Path,
                 asset_urls: str | Path = "data/manifest/asset_urls.csv",
                 device: str | None = None) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu"))
        self.space = LabelSpace.load(Path(label_map))
        ckpt_path = Path(ckpt_path)
        if ckpt_path.suffix == ".safetensors":
            import json

            from safetensors.torch import load_file
            cfg = json.loads((ckpt_path.parent / "config.json").read_text())
            state = load_file(ckpt_path)
            backbone = cfg["backbone"]
            n_families = cfg["n_families"]
            n_scripts = cfg.get("n_scripts", len(self.space.scripts))
        else:
            ck = torch.load(ckpt_path, map_location="cpu",
                            weights_only=False)
            state = ck["model"]
            backbone = ck["backbone"]
            n_families = ck["n_families"]
            n_scripts = ck.get("n_scripts", len(self.space.scripts))
        self.model = FontNet(backbone, n_families=n_families,
                             n_scripts=n_scripts, pretrained=False)
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)
        self.urls = AssetURLTable(asset_urls)
        self.clusters = build_clusters(self.space.families)
        # Open-set retrieval index (Phase 9): optional sibling dir of the ckpt
        index_dir = Path(ckpt_path).parent / "index"
        self.index = (FontIndex.load(index_dir)
                      if (index_dir / "index.npz").exists() else None)
        # family -> Indic scripts (from index prototypes; urls subsets as
        # fallback) — powers the script-consistency gate of the layer TTA
        self.family_scripts: dict[str, set[str]] = {}
        if self.index is not None:
            for r in self.index.rows:
                self.family_scripts.setdefault(r["family"], set()).add(
                    r["script"])
        else:
            subset_to_script = {v: k for k, v in SCRIPT_TO_SUBSET.items()}
            for fam, rows in self.urls._by_family.items():
                for r in rows:
                    s = subset_to_script.get(r["subset"])
                    if s:
                        self.family_scripts.setdefault(fam, set()).add(s)

    @classmethod
    def from_pretrained(cls, repo_or_dir: str | Path,
                        device: str | None = None,
                        revision: str | None = None) -> "Predictor":
        """Load from a Hugging Face model repo (e.g. ``loopdesk-ai/lipika``)
        or a local snapshot directory with the HF layout:
        model.safetensors + config.json + label_map.json + asset_urls.csv
        + index/."""
        d = Path(repo_or_dir)
        if not d.is_dir():
            from huggingface_hub import snapshot_download
            d = Path(snapshot_download(str(repo_or_dir), revision=revision))
        ckpt = d / "model.safetensors"
        if not ckpt.exists():  # fall back to a raw training run dir
            ckpt = d / "best.pt"
        return cls(ckpt, d / "label_map.json",
                   asset_urls=d / "asset_urls.csv", device=device)

    @torch.no_grad()
    def _layer_script_opinion(self, img: Image.Image, fam_probs,
                              min_conf: float = 0.75,
                              min_implied: float = 0.5
                              ) -> tuple[str, float] | None:
        """Re-run the script head on per-color ink layers; return a
        confident non-latin verdict that agrees with the script implied by
        the family distribution, else None. Two independent channels must
        name the same script: a clean ink layer (glyph shapes) and the
        family head (never fooled by shadow styling in observed failures);
        augmentation-noise layers rarely hit the exact same script."""
        mass: dict[str, float] = {}
        for i, fam in enumerate(self.space.families):
            ss = self.family_scripts.get(fam)
            if ss and len(ss) == 1:
                s = next(iter(ss))
                mass[s] = mass.get(s, 0.0) + float(fam_probs[i])
        implied = max(mass, key=mass.get) if mass else None
        if implied is None or mass[implied] < min_implied:
            return None
        layers = ink_layers(img)
        if not layers or not _has_shadow_pair(layers):
            return None
        batch, spans = [], []
        for layer in layers:
            ps = text_patches(layer)
            spans.append((len(batch), len(batch) + len(ps)))
            batch.extend(letterbox(q) for q in ps)
        out = self.model(torch.stack(batch).to(self.device))
        probs = torch.softmax(out["script"], dim=1).cpu()
        best = None
        for a, b in spans:
            sp = probs[a:b].mean(0)
            i = int(sp.argmax())
            s, pr = self.space.scripts[i], float(sp[i])
            if s == implied and pr >= min_conf and (
                    best is None or pr > best[1]):
                best = (s, pr)
        return best

    @torch.no_grad()
    def predict(self, img: Image.Image, top_k: int = 5) -> dict:
        patches = text_patches(img)
        # Polarity TTA: training is ~83% dark-on-light; solid dark fills
        # (banners/stickers, e.g. white text on a maroon slab) push the
        # input off-manifold and can flip the script head to latin. When
        # dark pixels dominate, also run an inverted pass and keep the
        # branch the script head is more confident about.
        n = len(patches)
        dark_frac = float(
            (np.asarray(_flatten_alpha(img).convert("L")) < 128).mean())
        polarity_tta = dark_frac > 0.35
        batch = list(patches)
        if polarity_tta:
            batch += [ImageOps.invert(p.convert("RGB")) for p in patches]
        x = torch.stack([letterbox(p) for p in batch]).to(self.device)
        out = self.model(x, return_features=True)
        polarity_correction = None
        if polarity_tta:
            sp = torch.softmax(out["script"], dim=1)
            conf_norm = float(sp[:n].mean(0).max())
            conf_inv = float(sp[n:].mean(0).max())
            if conf_inv > conf_norm + 0.10:  # margin: don't flip on jitter
                out = {k: v[n:] for k, v in out.items()}
                polarity_correction = {
                    "method": "inverted_tta",
                    "script_conf_normal": round(conf_norm, 4),
                    "script_conf_inverted": round(conf_inv, 4),
                }
            else:
                out = {k: v[:n] for k, v in out.items()}
        fam_probs = torch.softmax(out["family"], dim=1).mean(0).cpu()
        script_probs = torch.softmax(out["script"], dim=1).mean(0).cpu()
        # Resolution-aware tempering (IndicSTR12 finding): sub-18px source
        # glyphs are information-poor — LANCZOS upsampling feeds the model
        # legible-looking mush and it reports 0.99 on coin-flip inputs.
        # Temperature flattens confidence; argmax (accuracy) is unchanged.
        low_res = None
        lh_src = estimate_line_height(_flatten_alpha(img))
        eff_px = min(lh_src, img.height) if lh_src else (
            img.height if max(img.size) < 48 else None)
        if eff_px is not None and eff_px < 18:
            temp = min(18.0 / max(eff_px, 6.0), 3.0)
            fam_probs = torch.softmax(
                fam_probs.clamp_min(1e-9).log() / temp, dim=0)
            script_probs = torch.softmax(
                script_probs.clamp_min(1e-9).log() / temp, dim=0)
            low_res = {"line_height_px": round(eff_px, 1),
                       "temperature": round(temp, 2)}
        weight_os2 = target_to_weight(
            float(torch.sigmoid(out["weight"]).mean()))
        italic_p = float(torch.sigmoid(out["italic"]).mean())

        script_idx = int(script_probs.argmax())
        script = self.space.scripts[script_idx]
        script_conf = float(script_probs[script_idx])
        script_correction = None
        if script == "latin":
            # Second opinion for stylized text: drop shadows/outlines double
            # every stroke and fool the script head; a single ink layer is a
            # clean rendering. Latin glyphs stay latin under masking, so a
            # confident Indic verdict on a layer is trustworthy.
            second = self._layer_script_opinion(img, fam_probs)
            if second is not None:
                script, script_conf = second
                script_correction = {"from": "latin",
                                     "method": "ink_layer_tta"}
        snapped = snap_weight(weight_os2)
        italic = italic_p > 0.5

        results = []
        for p, idx in zip(*fam_probs.topk(min(top_k, len(fam_probs)))):
            family = self.space.families[int(idx)]
            entry = {
                "family": family,
                "confidence": round(float(p), 4),
                "weight": snapped,
                "weight_raw": round(weight_os2, 1),
                "italic": italic,
                "italic_prob": round(italic_p, 3),
            }
            url = self.urls.lookup(family, script, snapped, italic)
            entry.update(url or {"woff2_url": None, "provider": None})
            results.append(entry)

        top_conf = float(results[0]["confidence"]) if results else 0.0

        # Series grouping (near-duplicate regional variants split confidence;
        # sum it back per series over the full distribution).
        cluster_mass: dict[str, float] = {}
        cluster_members: dict[str, list[tuple[float, int]]] = {}
        for i, fam in enumerate(self.space.families):
            c = self.clusters[fam]
            p = float(fam_probs[i])
            cluster_mass[c] = cluster_mass.get(c, 0.0) + p
            cluster_members.setdefault(c, []).append((p, i))
        grouped = []
        for c, mass in sorted(cluster_mass.items(), key=lambda kv: -kv[1])[:top_k]:
            members = sorted(cluster_members[c], reverse=True)
            top_fam = self.space.families[members[0][1]]
            entry = {
                "name": c,
                "confidence": round(mass, 4),
                "top_family": top_fam,
                "n_variants": len(members),
                "variants": [
                    {"family": self.space.families[i], "confidence": round(p, 4)}
                    for p, i in members[:5] if p >= 0.005] or
                    [{"family": top_fam, "confidence": round(members[0][0], 4)}],
                "weight": snapped,
                "italic": italic,
            }
            url = self.urls.lookup(top_fam, script, snapped, italic)
            entry.update(url or {"woff2_url": None, "provider": None})
            grouped.append(entry)

        grouped_top = float(grouped[0]["confidence"]) if grouped else 0.0
        quality = ("high" if grouped_top >= 0.70 else
                   "medium" if grouped_top >= 0.30 else "low")

        # Open-set retrieval channel (Phase 9): cosine over prototype index.
        retrieval = None
        if self.index is not None:
            f = out["features"].cpu().numpy()
            f = f / np.linalg.norm(f, axis=1, keepdims=True).clip(min=1e-8)
            q = f.mean(0)
            q = q / np.linalg.norm(q).clip(min=1e-8)
            nearest = self.index.search(q, top_k)
            for h in nearest:
                h["trained"] = h["family"] in self.space.family_to_idx
                url = self.urls.lookup(h["family"], script, snapped, italic)
                h.update(url or {"woff2_url": None, "provider": None})
            max_sim = nearest[0]["similarity"] if nearest else 0.0
            # Per-family bar (index/calibrate.py) when available; global
            # p05 threshold as fallback for uncalibrated (added) families.
            thr = None
            if nearest:
                thr = (self.index.config.get("family_thresholds") or {}).get(
                    nearest[0]["family"])
            if thr is None:
                thr = self.index.config.get("unknown_threshold")
            retrieval = {
                "nearest": nearest,
                "max_similarity": max_sim,
                "unknown_font": bool(thr is not None and script != "latin"
                                     and max_sim < thr),
            }

        resp = {
            "script": script,
            "script_confidence": round(script_conf, 4),
            "match_quality": quality,
            "uncertain": top_conf < 0.15,
            "n_patches": len(patches),
            "predictions": results,
            "grouped_predictions": grouped,
        }
        if polarity_correction is not None:
            resp["polarity_correction"] = polarity_correction
            resp["note"] = ("Light-on-dark text detected: results come from "
                            "the tone-inverted image.")
        if low_res is not None:
            resp["low_resolution"] = low_res
            resp["uncertain"] = resp["uncertain"] or top_conf < 0.30
            resp["note"] = ("Very small source text (~"
                            f"{low_res['line_height_px']}px): confidence has "
                            "been reduced — details that distinguish fonts "
                            "are not resolvable at this size.")
        if script_correction is not None:
            resp["script_correction"] = script_correction
            resp["note"] = ("Stylized text detected (shadow/outline layers): "
                            "script identified from the dominant ink layer.")
        if retrieval is not None:
            resp["retrieval"] = retrieval
            if retrieval["unknown_font"]:
                resp["match_quality"] = "low"
                # Script verdict comes from the same features that failed to
                # match the catalog: for unfamiliar (e.g. display) styles the
                # script head can confidently misfire, so downgrade it too.
                resp["script_uncertain"] = True
                resp["note"] = ("No close match in the catalog — this font "
                                "is likely not in the training set, and the "
                                "script guess may be unreliable for "
                                "unfamiliar display styles. Nearest catalog "
                                "fonts are shown as best guesses.")
        if script == "latin":
            resp["note"] = ("Text appears to be Latin/English. Family results "
                            "reflect the Latin companion glyphs of Indic "
                            "fonts and may be unreliable for non-Indic fonts.")
        return resp
