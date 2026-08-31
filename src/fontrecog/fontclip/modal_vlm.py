"""P0b VLM pass: score 595 family specimens on the 46-attr vocabulary.

Self-hosted Qwen2.5-VL-72B-Instruct-AWQ via vLLM on one H100 — no external
API. Two sampling passes (different temperature/seed) per specimen; results
land on the data volume as JSON per pass for later fusion.

Usage:
  modal run -d src/fontrecog/fontclip/modal_vlm.py::score_all
  modal run src/fontrecog/fontclip/modal_vlm.py::score_all --limit 3  # smoke
"""

from __future__ import annotations

import json

import modal

MODEL = "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"

app = modal.App("fontclip-vlm")
data_vol = modal.Volume.from_name("fontrecog-data")
hf_cache = modal.Volume.from_name("fontclip-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.7.3",
        "transformers==4.49.0",
        "qwen-vl-utils==0.0.10",
        "pillow",
    )
    .env({"HF_HOME": "/root/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
)

SPEC_DIR = "/root/data/fontclip/specimens"
VOCAB = "/root/data/fontclip/vocab.json"
OUT_DIR = "/root/data/fontclip/vlm"


def _prompt(vocab: list[dict], scripts: list[str]) -> str:
    lines = "\n".join(f"- {a['name']}: {a['definition']}" for a in vocab)
    return (
        "You are a professional typographer evaluating a typeface specimen "
        f"({', '.join(scripts)} script). Score the typeface 0-100 on EVERY "
        "attribute below. 0 = completely absent, 50 = neutral/unsure, "
        "100 = extreme. Judge only the letterforms, not the words' meaning.\n"
        f"{lines}\n"
        "Answer with a single JSON object mapping every attribute name to an "
        "integer score. No other text."
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=4 * 3600,
    volumes={"/root/data": data_vol, "/root/hf": hf_cache},
)
def score_all(limit: int = 0, passes: int = 2, attrs: str = "",
              tag: str = ""):
    import base64
    from pathlib import Path

    from vllm import LLM, SamplingParams

    vocab = json.loads(Path(VOCAB).read_text())["attributes"]
    if attrs:  # score only a named subset (e.g. attrs added after a pass)
        want = {a.strip() for a in attrs.split(",") if a.strip()}
        vocab = [a for a in vocab if a["name"] in want]
        missing = want - {a["name"] for a in vocab}
        if missing:
            raise SystemExit(f"attrs not in vocab: {sorted(missing)}")
    names = [a["name"] for a in vocab]
    index = json.loads((Path(SPEC_DIR) / "index.json").read_text())
    fams = sorted(index)
    if limit:
        fams = fams[:limit]
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.92,
              limit_mm_per_prompt={"image": 1})

    def req(fam: str) -> dict:
        meta = index[fam]
        img_b = (Path(SPEC_DIR) / meta["file"]).read_bytes()
        b64 = base64.b64encode(img_b).decode()
        return {
            "prompt": None,
            "fam": fam,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text",
                     "text": _prompt(vocab, meta["scripts"])},
                ],
            }],
        }

    def parse(txt: str) -> dict | None:
        t = txt.strip()
        if t.startswith("```"):
            t = t.strip("`")
            t = t[t.find("{"):]
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j <= i:
            return None
        try:
            d = json.loads(t[i:j + 1])
        except json.JSONDecodeError:
            return None
        out = {}
        for k in names:
            v = d.get(k)
            if isinstance(v, (int, float)):
                out[k] = max(0, min(100, int(v)))
        return out if len(out) >= len(names) * 0.8 else None

    for p in range(passes):
        sp = SamplingParams(temperature=0.2 if p == 0 else 0.7,
                            seed=17 + p, max_tokens=1200)
        out_file = Path(OUT_DIR) / f"pass{p}{tag}.json"
        done = json.loads(out_file.read_text()) if out_file.exists() else {}
        todo = [f for f in fams if f not in done]
        print(f"pass {p}: {len(todo)} to score ({len(done)} already done)")
        BATCH = 16
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            reqs = [req(f) for f in chunk]
            outs = llm.chat([r["messages"] for r in reqs], sp)
            for r, o in zip(reqs, outs):
                scores = parse(o.outputs[0].text)
                if scores:
                    done[r["fam"]] = scores
                else:
                    print(f"  PARSE FAIL {r['fam']}: "
                          f"{o.outputs[0].text[:120]!r}")
            out_file.write_text(json.dumps(done, ensure_ascii=False))
            data_vol.commit()
            print(f"  pass {p}: {min(i + BATCH, len(todo))}/{len(todo)}")
        print(f"pass {p} complete: {len(done)}/{len(fams)} scored")
    print("all passes done")
