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

# Result card for text→font search: sample rendered in the hosted WOFF2
# (or specimen-image fallback), attribute chips, similarity bar.
SEARCH_CARD = """
<div style="border:{border}; border-radius:10px; padding:12px 16px; margin:8px 0; background:#fff; color:#222;">
  {face}
  <div style="display:flex; justify-content:space-between; align-items:baseline;">
    <b style="font-size:1.05em;">{rank}. {family}</b>
    <span style="font-weight:600;" title="cosine similarity to your description">{score:.3f}</span>
  </div>
  <div style="height:5px; background:#e4e4e4; border-radius:3px; margin:6px 0 2px;">
    <div style="width:{pct:.0f}%; height:5px; background:#0ea5a3; border-radius:3px;"></div>
  </div>
  {sample}
  <div style="margin:6px 0 2px;">{chips}</div>
  <div style="color:#777; font-size:0.8em;">{meta}</div>
</div>"""

SEARCH_CHIP = ("<span style='background:#e6f4f4; color:#0b6e6c; "
               "border-radius:10px; padding:2px 9px; font-size:0.75em; "
               "margin-right:5px; white-space:nowrap;'>{}</span>")

SEARCH_EXAMPLES = [
    ["a very heavy Devanagari font for posters", "devanagari", False],
    ["a thin delicate Bengali font", "bengali", False],
    ["a round playful Tamil font", "tamil", False],
    ["a calligraphic Malayalam font", "malayalam", False],
    ["an elegant serif Kannada font", "kannada", False],
    ["a friendly rounded Gurmukhi font", "gurmukhi", False],
    ["a retro 90s desktop-publishing Hindi font", "devanagari", True],
]

SPECIMEN_URL = ("https://huggingface.co/loopdesk-ai/lipika-fontclip"
                "/resolve/main/specimens/{}.png")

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
        gr.Markdown("# Lipika — Indic Font Intelligence\n"
                    "*लिपिका — the scribe.* **Recognize**: upload an image "
                    "of Indian-script text → font family, properties, and "
                    "hosted WOFF2 URLs. **Search**: describe a font in "
                    "English → matching families "
                    "([fontclip-indic](https://huggingface.co/loopdesk-ai/"
                    "lipika-fontclip)). By "
                    "[Loopdesk](https://huggingface.co/loopdesk-ai).")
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
            scripts = sorted(set(searcher.scripts))
            with gr.Tab("Search by description"):
                gr.Markdown(
                    "Describe the font you want in plain English — "
                    "**fontclip-indic** ranks all catalog families by how "
                    "well they match. Previews render in the actual font "
                    "(hosted WOFF2).")
                with gr.Row():
                    q = gr.Textbox(label="description", scale=4,
                                   placeholder="a heavy round Devanagari "
                                               "font for posters")
                    btn = gr.Button("Search", variant="primary", scale=1)
                with gr.Row():
                    sc = gr.Dropdown(["any"] + scripts, value="any",
                                     label="script")
                    kk = gr.Slider(3, 20, value=10, step=1,
                                   label="results")
                    leg = gr.Checkbox(
                        value=False,
                        label="include legacy (90s DTP) fonts",
                        info="326 non-Unicode Kruti Dev/DevLys-era "
                             "families, hidden by default")
                shtml = gr.HTML()
                with gr.Accordion("raw response (JSON)", open=False):
                    sjs = gr.JSON(show_label=False)

                def _search_sample(fam: str, res: dict, i: int) -> tuple:
                    """(face_css, sample_div) — WOFF2 render, converted
                    legacy text, or specimen-image fallback."""
                    m = searcher.meta[fam]
                    weight = {"heavy": 800, "light": 300}.get(
                        res["matched_face"], 400)
                    url = predictor.urls.lookup(
                        fam, res["matched_script"], weight, False)
                    enc = m.get("encoding")
                    if url and url.get("woff2_url"):
                        if enc and enc in CONVERTERS:
                            text = _html.escape(
                                convert("देवनागरी अआइई", enc))
                        else:
                            text = (SAMPLE_BY_SUBSET.get(
                                url["hosted_subset"])
                                or SAMPLE_BY_SCRIPT.get(
                                    res["matched_script"], "Aa"))
                        face = (f'<style>@font-face {{ font-family: '
                                f'"sf{i}"; src: url("{url["woff2_url"]}") '
                                f'format("woff2"); }}</style>')
                        sample = (f'<div style="font-family:\'sf{i}\'; '
                                  f'font-size:2.1em; line-height:1.6; '
                                  f'margin:4px 0 2px; overflow:hidden;">'
                                  f'{text}</div>')
                        return face, sample
                    spec = SPECIMEN_URL.format(
                        fam.replace(" ", "_"))
                    sample = (f'<img src="{spec}" alt="{_html.escape(fam)} '
                              f'specimen" style="max-width:100%; '
                              f'max-height:56px; margin:6px 0 2px; '
                              f'border-radius:4px;" '
                              f'onerror="this.style.display=\'none\'">')
                    return "", sample

                def do_search(text: str, script: str, k: int,
                              legacy: bool):
                    if not text or not text.strip():
                        return "", {}
                    stats = searcher.search_with_stats(
                        text, k=int(k),
                        script=None if script == "any" else script,
                        include_legacy=legacy)
                    results = stats["results"]
                    filt = [] if script == "any" else [f"script: {script}"]
                    filt.append("legacy included" if legacy
                                else "legacy excluded")
                    head = (f"<p style='padding:6px 10px;"
                            f"background:#e6f4f4; border-radius:6px'>"
                            f"🔎 <b>{stats['n_candidates']} families "
                            f"matched</b> ({', '.join(filt)}) — showing "
                            f"top {stats['n_shown']}.</p>")
                    if not results:
                        return (head + "<p>No families in this filter — "
                                "try another script or include legacy "
                                "fonts.</p>", stats)
                    top_s = max(results[0]["score"], 1e-6)
                    cards = [head]
                    for i, r in enumerate(results, 1):
                        fam = r["family"]
                        attrs = searcher.meta[fam].get("attrs", {})
                        strong = sorted(
                            ((a, v) for a, v in attrs.items() if v >= 60),
                            key=lambda x: -x[1])[:4]
                        chips = "".join(
                            SEARCH_CHIP.format(f"{a} {v:.0f}")
                            for a, v in strong) or (
                            SEARCH_CHIP.format("no strong attributes"))
                        face, sample = _search_sample(fam, r, i)
                        meta_bits = [
                            f"matched {r['matched_script']} · "
                            f"{r['matched_face']} face",
                            "scripts: " + ", ".join(r["scripts"])]
                        cards.append(SEARCH_CARD.format(
                            face=face, rank=i,
                            family=_html.escape(fam),
                            score=r["score"],
                            pct=100 * r["score"] / top_s,
                            sample=sample, chips=chips,
                            border=("2px solid #0ea5a3" if i == 1
                                    else "1px solid #ccc"),
                            meta=" · ".join(meta_bits)))
                    return "".join(cards), stats

                btn.click(do_search, [q, sc, kk, leg], [shtml, sjs])
                q.submit(do_search, [q, sc, kk, leg], [shtml, sjs])
                gr.Examples(examples=SEARCH_EXAMPLES,
                            inputs=[q, sc, leg],
                            fn=lambda t, s, l: do_search(t, s, 10, l),
                            outputs=[shtml, sjs],
                            run_on_click=True, cache_examples=False,
                            label="try a description")
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="local run dir (best.pt + label_map.json)")
    ap.add_argument("--repo", default=None, help="HF Hub repo id, e.g. loopdesk-ai/lipika")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--fontclip-index", default=None,
                    help="fontclip index.npz to enable the search tab")
    ap.add_argument("--fontclip-ckpt", default=None,
                    help="local LoRA adapter dir (overrides index meta)")
    args = ap.parse_args()

    if args.repo:
        predictor = Predictor.from_pretrained(args.repo)
    else:
        run = Path(args.run or "runs/smoke-l4")
        predictor = Predictor(run / "best.pt", run / "label_map.json")
    searcher = None
    if args.fontclip_index:
        from fontrecog.fontclip.search import FontClipSearcher
        searcher = FontClipSearcher(Path(args.fontclip_index),
                                    ckpt=args.fontclip_ckpt)
    build_app(predictor, searcher=searcher).launch(server_port=args.port)


if __name__ == "__main__":
    main()
