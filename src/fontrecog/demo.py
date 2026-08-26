"""Gradio demo (Q13): upload an image -> top-5 fonts + WOFF2 preview cards.

    .venv/bin/python -m fontrecog.demo --run runs/smoke-l4

Each prediction card loads the actual hosted WOFF2 via @font-face and shows
the family name rendered in itself (proof the URL works).
"""

from __future__ import annotations

import argparse
import csv
import html as _html
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image

from fontrecog.data.legacy_encodings import CONVERTERS, convert
from fontrecog.infer import Predictor
from fontrecog.infer.predictor import SCRIPT_TO_SUBSET

CARD = """
<div style="border:{border}; border-radius:10px; padding:12px 16px; margin:8px 0; background:#fff; color:#222;">
  <style>@font-face {{ font-family: "pf{i}"; src: url("{url}") format("woff2"); }}</style>
  <div style="display:flex; justify-content:space-between; align-items:baseline;">
    <b style="font-size:1.05em;">{rank}. {family}</b>
    <span style="font-weight:600;">{conf:.1%}</span>
  </div>
  <div style="height:5px; background:#e4e4e4; border-radius:3px; margin:6px 0 2px;">
    <div style="width:{pct:.0f}%; height:5px; background:#7c5cd6; border-radius:3px;"></div>
  </div>
  <div style="font-family:'pf{i}'; font-size:2.2em; line-height:1.5; margin:4px 0 2px; overflow:hidden;">{sample}</div>
  <div style="color:#777; font-size:0.8em;">{meta}</div>
  <div style="font-size:0.78em; margin-top:4px;"><a href="{url}" target="_blank" title="{url}">⬇ {fname}</a> <span style="color:#999;">· {host}</span></div>
</div>"""

NO_URL_CARD = """
<div style="border:{border}; border-radius:10px; padding:12px 16px; margin:8px 0; background:#fff; color:#222;">
  <div style="display:flex; justify-content:space-between; align-items:baseline;">
    <b style="font-size:1.05em;">{rank}. {family}</b>
    <span style="font-weight:600;">{conf:.1%}</span>
  </div>
  <div style="height:5px; background:#e4e4e4; border-radius:3px; margin:6px 0 2px;">
    <div style="width:{pct:.0f}%; height:5px; background:#7c5cd6; border-radius:3px;"></div>
  </div>
  <div style="color:#bbb; font-size:2.2em; line-height:1.5; margin:4px 0 2px;">{sample} *</div>
  <div style="color:#777; font-size:0.8em;">{meta} · system-font preview — no hosted WOFF2 yet</div>
</div>"""

# Compact per-hit card for the retrieval (visual similarity) row.
RETR_CARD = """
<div style="border:1px solid #ccc; border-radius:8px; padding:6px 10px; width:122px; background:#fff; color:#222;">
  {face}
  <div style="{sample_style}font-size:1.5em; line-height:1.5; margin:2px 0; overflow:hidden; white-space:nowrap;">{sample}</div>
  <div style="font-size:0.78em; font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="{family}">{family}</div>
  <div style="font-size:0.7em; color:#777; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="{detail}">{detail}</div>
  <div style="height:4px; background:#e4e4e4; border-radius:2px; margin-top:5px;">
    <div style="width:{pct:.0f}%; height:4px; background:#7c5cd6; border-radius:2px;"></div>
  </div>
  <div style="font-size:0.72em; color:#555; margin-top:2px;">{sim:.0%} similar</div>
</div>"""

SAMPLE_BY_SCRIPT = {
    "latin": "Sphinx Aa Gg Rr",
    "devanagari": "देवनागरी अआइई", "bengali": "বাংলা অআইঈ",
    "gurmukhi": "ਗੁਰਮੁਖੀ ੳਅੲ", "gujarati": "ગુજરાતી અઆઇ",
    "odia": "ଓଡ଼ିଆ ଅଆଇ", "tamil": "தமிழ் அஆஇ",
    "telugu": "తెలుగు అఆఇ", "kannada": "ಕನ್ನಡ ಅಆಇ",
    "malayalam": "മലയാളം അആഇ", "perso_arabic": "اردو زبان",
    "ol_chiki": "ᱚᱞ ᱪᱤᱠᱤ", "meetei_mayek": "ꯃꯤꯇꯩ ꯃꯌꯦꯛ",
}
# asset_urls.csv subset names (hosted_subset) -> preview text. A sibling hit
# often ships a different-script subset than the query (Mukta Mahee under a
# tamil query hosts gurmukhi glyphs) — previewing the query script would
# render tofu.
SAMPLE_BY_SUBSET = {
    "latin": SAMPLE_BY_SCRIPT["latin"],
    "devanagari": SAMPLE_BY_SCRIPT["devanagari"],
    "bengali": SAMPLE_BY_SCRIPT["bengali"],
    "gurmukhi": SAMPLE_BY_SCRIPT["gurmukhi"],
    "gujarati": SAMPLE_BY_SCRIPT["gujarati"],
    "oriya": SAMPLE_BY_SCRIPT["odia"],
    "tamil": SAMPLE_BY_SCRIPT["tamil"],
    "telugu": SAMPLE_BY_SCRIPT["telugu"],
    "kannada": SAMPLE_BY_SCRIPT["kannada"],
    "malayalam": SAMPLE_BY_SCRIPT["malayalam"],
    "arabic": SAMPLE_BY_SCRIPT["perso_arabic"],
    "ol-chiki": SAMPLE_BY_SCRIPT["ol_chiki"],
    "meetei-mayek": SAMPLE_BY_SCRIPT["meetei_mayek"],
}

# Key order for the raw-response panel: verdict -> flags -> notes -> details.
RAW_ORDER = [
    "script", "script_confidence", "script_uncertain", "match_quality",
    "uncertain", "n_patches", "note", "polarity_correction",
    "script_correction", "predictions", "grouped_predictions", "retrieval",
]


def load_legacy_encodings(
        manifest: str | Path = "data/manifest/fonts_manifest.csv",
) -> dict[str, str]:
    """family -> legacy encoding for glyph-coded fonts (KrutiDev, DevLys…).

    Their cmaps map ASCII codes to Devanagari shapes: previews must go
    through the converter or they render as tofu."""
    enc: dict[str, str] = {}
    p = Path(manifest)
    if not p.exists():
        return enc
    with open(p) as fh:
        for r in csv.DictReader(fh):
            if r.get("encoding") in CONVERTERS:
                enc[r["family"]] = r["encoding"]
    return enc


def build_app(predictor: Predictor, examples: list[str] | None = None,
              searcher=None):
    import gradio as gr

    legacy_enc = load_legacy_encodings()

    def recognize(img: Image.Image):
        if img is None:
            return "", {}
        res = predictor.predict(img, top_k=5)
        query_subset = SCRIPT_TO_SUBSET.get(res["script"], res["script"])

        def sample_for(p: dict) -> str:
            enc = legacy_enc.get(p["family"])
            if enc:
                return _html.escape(convert("देवनागरी अआइई", enc))
            return (SAMPLE_BY_SUBSET.get(p.get("hosted_subset") or "")
                    or SAMPLE_BY_SCRIPT.get(res["script"], "Aa"))

        def meta_for(p: dict) -> str:
            w, raw = p["weight"], p.get("weight_raw")
            parts = [f"weight {w}"
                     + (f" (raw {raw:.0f})" if raw is not None
                        and abs(raw - w) >= 25 else "")]
            ip = p.get("italic_prob")
            parts.append("italic" if p["italic"] else "upright")
            if ip is not None and 0.2 < ip < 0.8:
                parts[-1] += f" ({ip:.0%} italic)"
            if p.get("provider"):
                parts.append(p["provider"])
            hw, hs = p.get("hosted_weight"), p.get("hosted_subset")
            preview = [f"@{hw}" if hw and hw != w else "",
                       hs if hs and hs != query_subset else ""]
            preview = " ".join(x for x in preview if x)
            if preview:
                parts.append(f"preview {preview}")
            return " · ".join(parts)

        quality = res.get("match_quality", "high")
        banner = {
            "high": "<p style='padding:6px 10px;background:#e6f6e6;"
                    "border-radius:6px'>✅ <b>Confident match</b></p>",
            "medium": "<p style='padding:6px 10px;background:#fff7e0;"
                      "border-radius:6px'>🟡 <b>Likely candidates</b> — "
                      "compare the previews below.</p>",
            "low": "<p style='padding:6px 10px;background:#fdeaea;"
                   "border-radius:6px'>🔴 <b>Uncertain</b> — best guesses; "
                   "font may not be in the catalog yet. Try a tighter, "
                   "larger crop of the text.</p>",
        }[quality]
        script_txt = (f"script: <b>{res['script']}?</b> "
                      f"({res['script_confidence']:.1%} — unreliable, "
                      f"unfamiliar style)"
                      if res.get("script_uncertain") else
                      f"script: <b>{res['script']}</b> "
                      f"({res['script_confidence']:.1%})")
        cards = [banner, f"<p>{script_txt}</p>"]
        pc = res.get("polarity_correction")
        if pc:
            cards.append(
                f"<p style='padding:6px 10px;background:#eef;"
                f"border-radius:6px'>🔄 <b>Light-on-dark handled:</b> "
                f"tone-inverted branch won (script conf "
                f"{pc['script_conf_normal']:.0%} → "
                f"{pc['script_conf_inverted']:.0%}).</p>")
        sc = res.get("script_correction")
        if sc:
            cards.append(
                f"<p style='padding:6px 10px;background:#eef;"
                f"border-radius:6px'>🎨 <b>Stylized text handled:</b> script "
                f"corrected from <i>{sc['from']}</i> via ink-layer "
                f"analysis.</p>")
        if res.get("note"):
            cards.append(f"<p style='padding:6px 10px;background:#eef;"
                         f"border-radius:6px'>ℹ️ {res['note']}</p>")
        grouped = res.get("grouped_predictions", [])
        top = grouped[0] if grouped else None
        if top and top["n_variants"] > 1 and len(top["variants"]) > 1:
            variants = " · ".join(
                f"{v['family']} {v['confidence']:.0%}" for v in top["variants"])
            cards.append(
                f"<p style='padding:6px 10px;background:#eef6ff;"
                f"border-radius:6px'>👪 <b>{top['name']} series</b> "
                f"{top['confidence']:.1%} — closely related regional variants "
                f"of one design: {variants}</p>")
        ret = res.get("retrieval")
        if ret and ret.get("nearest"):
            n0 = ret["nearest"][0]
            extra = ("" if n0.get("trained", True)
                     else " <i>(index-only — recognized without retraining)</i>")
            head = ("⚠️ likely <b>not in catalog</b> — nearest lookalikes:"
                    if ret.get("unknown_font") else
                    f"🔎 <b>visual match:</b> {n0['family']} "
                    f"{n0['similarity']:.1%}{extra}")
            hit_cards = []
            for j, h in enumerate(ret["nearest"][:5]):
                enc = legacy_enc.get(h["family"])
                if enc:
                    sample = _html.escape(convert("देवनागरी अआइई", enc))
                else:
                    sample = (SAMPLE_BY_SUBSET.get(h.get("hosted_subset") or "")
                              or SAMPLE_BY_SCRIPT.get(h.get("script", ""), "Aa"))
                details = [h.get("script") or "", h.get("source") or ""]
                if not h.get("trained", True):
                    details.append("index-only")
                if h.get("woff2_url"):
                    face = (f'<style>@font-face {{ font-family: "rf{j}"; '
                            f'src: url("{h["woff2_url"]}") format("woff2"); '
                            f'}}</style>')
                    style = f"font-family:'rf{j}'; "
                else:
                    face, style = "", "color:#bbb; "
                    sample += " *"
                    details.append("system-font preview")
                hit_cards.append(RETR_CARD.format(
                    face=face, sample_style=style, sample=sample,
                    family=_html.escape(h["family"]),
                    detail=" · ".join(d for d in details if d),
                    pct=h["similarity"] * 100, sim=h["similarity"]))
            cards.append(
                f"<div style='padding:8px 10px;background:#f3eefc;"
                f"border-radius:6px'><p style='margin:0 0 6px'>{head}</p>"
                f"<div style='display:flex; gap:8px; flex-wrap:wrap;'>"
                f"{''.join(hit_cards)}</div></div>")
        for i, p in enumerate(res["predictions"], 1):
            border = ("2px solid #7c5cd6" if i == 1
                      else "1px solid #ccc")
            if p.get("woff2_url"):
                url = p["woff2_url"]
                fname = url.rsplit("/", 1)[-1].removeprefix("?f=")
                host = urlparse(url).netloc
                cards.append(CARD.format(
                    i=i, rank=i, family=p["family"], conf=p["confidence"],
                    pct=p["confidence"] * 100, border=border,
                    meta=meta_for(p), url=url, fname=fname, host=host,
                    sample=sample_for(p)))
            else:
                cards.append(NO_URL_CARD.format(
                    rank=i, family=p["family"], conf=p["confidence"],
                    pct=p["confidence"] * 100, border=border,
                    meta=meta_for(p), sample=sample_for(p)))
        cards.append(
            f"<p style='color:#888; font-size:0.8em;'>analyzed "
            f"{res.get('n_patches', '?')} patch(es) · match quality: "
            f"{quality}</p>")
        raw = {k: res[k] for k in RAW_ORDER if k in res}
        raw.update({k: v for k, v in res.items() if k not in raw})
        return "".join(cards), raw

    with gr.Blocks(title="Lipika — Indic Font Recognizer") as demo:
        gr.Markdown("# Lipika — Indic Font Recognizer\n"
                    "*लिपिका — the scribe.* Upload an image of Indian-script "
                    "text → font family, properties, and hosted WOFF2 URLs. "
                    "By [Loopdesk](https://huggingface.co/loopdesk-ai).")
        with gr.Tab("Recognize"):
            with gr.Row():
                inp = gr.Image(type="pil", label="text image")
                with gr.Column():
                    html = gr.HTML(label="predictions")
                    with gr.Accordion("raw response (JSON)", open=False):
                        js = gr.JSON(show_label=False)
            inp.change(recognize, inp, [html, js])
            if examples:
                gr.Examples(examples=examples, inputs=inp,
                            label="try an example")
        if searcher is not None:
            scripts = sorted({s for i in range(len(searcher.scripts))
                              for s in [searcher.scripts[i]]})
            with gr.Tab("Search by description"):
                gr.Markdown("Describe the font you want in plain English "
                            "(fontclip-indic).")
                with gr.Row():
                    q = gr.Textbox(label="description",
                                   placeholder="a heavy round Devanagari "
                                               "font for posters")
                    sc = gr.Dropdown(["any"] + scripts, value="any",
                                     label="script")
                    leg = gr.Checkbox(value=False,
                                      label="include legacy (90s DTP) fonts")
                out = gr.JSON(label="matches")

                def do_search(text: str, script: str, legacy: bool):
                    if not text.strip():
                        return []
                    return searcher.search(
                        text, k=10,
                        script=None if script == "any" else script,
                        include_legacy=legacy)

                q.submit(do_search, [q, sc, leg], out)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="local run dir (best.pt + label_map.json)")
    ap.add_argument("--repo", default=None, help="HF Hub repo id, e.g. loopdesk-ai/lipika")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--fontclip-index", default=None,
                    help="fontclip index.npz to enable the search tab")
    args = ap.parse_args()

    if args.repo:
        predictor = Predictor.from_pretrained(args.repo)
    else:
        run = Path(args.run or "runs/smoke-l4")
        predictor = Predictor(run / "best.pt", run / "label_map.json")
    searcher = None
    if args.fontclip_index:
        from fontrecog.fontclip.search import FontClipSearcher
        searcher = FontClipSearcher(Path(args.fontclip_index))
    build_app(predictor, searcher=searcher).launch(server_port=args.port)


if __name__ == "__main__":
    main()
