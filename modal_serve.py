"""Modal serving app (Phase 7): JSON API for font recognition.

Deploy (after a training run exists on the fontrecog-ckpt Volume):
    modal deploy modal_serve.py

The endpoint loads runs/<RUN_NAME>/best.pt from the checkpoint Volume.
Pick the run with: modal deploy modal_serve.py  (RUN_NAME env below)

POST /predict  JSON {"image_b64": <base64 image>, "top_k": 5}  ->
    {"script": ..., "script_confidence": ...,
     "match_quality": "high"|"medium"|"low",   # ≥0.70 / 0.30–0.70 / <0.30
     "uncertain": bool, "n_patches": int,
     "predictions": [{family, confidence, weight, italic, woff2_url, ...}]}
"""

from __future__ import annotations

import os

import modal

RUN_NAME = os.environ.get("FONTRECOG_RUN", "smoke-l4")

app = modal.App("fontrecog-serve")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libfribidi0", "libharfbuzz0b")
    .pip_install(
        "torch>=2.4", "timm>=1.0", "pillow>=10.0", "numpy",
        "pandas>=2.1", "fastapi[standard]", "python-multipart",
        "requests>=2.31", "fonttools>=4.50", "tqdm",
    )
    .env({"PYTHONPATH": "/root", "FONTRECOG_RUN": RUN_NAME})
    .add_local_dir("src/fontrecog", remote_path="/root/fontrecog")
    .add_local_file("data/manifest/asset_urls.csv",
                    remote_path="/root/data/manifest/asset_urls.csv")
)

ckpt_vol = modal.Volume.from_name("fontrecog-ckpt")
assets_vol = modal.Volume.from_name("fontrecog-assets")


@app.cls(
    image=image,
    volumes={"/root/runs": ckpt_vol, "/root/assets": assets_vol},
    scaledown_window=300,
    cpu=4,
    enable_memory_snapshot=True,
)
class FontRecogService:
    @modal.enter(snap=True)
    def load(self) -> None:
        os.chdir("/root")
        from fontrecog.infer import Predictor

        run_dir = f"/root/runs/{os.environ.get('FONTRECOG_RUN', RUN_NAME)}"
        self.predictor = Predictor(
            f"{run_dir}/best.pt", f"{run_dir}/label_map.json",
            asset_urls="/root/data/manifest/asset_urls.csv", device="cpu")
        print(f"loaded {RUN_NAME}")

    @modal.fastapi_endpoint(method="POST", docs=True)
    def predict(self, item: dict) -> dict:
        """Body: {"image_b64": <base64 image>, "top_k": 5}"""
        import base64
        import io

        from PIL import Image

        img = Image.open(io.BytesIO(base64.b64decode(item["image_b64"])))
        return self.predictor.predict(img, top_k=int(item.get("top_k", 5)))

    @modal.fastapi_endpoint(method="GET")
    def font(self, f: str = ""):
        """Self-hosted WOFF2 (KrutiDev/Lohit — no upstream host). ?f=<slug>.woff2"""
        import re

        from fastapi import HTTPException
        from fastapi.responses import FileResponse

        if not re.fullmatch(r"[a-z0-9-]+\.woff2", f):
            raise HTTPException(400, "bad font name")
        path = f"/root/assets/woff2/{f}"
        if not os.path.exists(path):
            raise HTTPException(404, "unknown font")
        return FileResponse(
            path, media_type="font/woff2",
            headers={"Access-Control-Allow-Origin": "*",
                     "Cache-Control": "public, max-age=31536000, immutable"})


@app.local_entrypoint()
def smoke() -> None:
    """Quick check: POST a val-shard image at the deployed endpoint."""
    import base64
    import json
    import urllib.request

    svc = FontRecogService()
    url = svc.predict.get_web_url()
    print("endpoint:", url)
    b64 = base64.b64encode(
        open("data/val_shards/images/000394.png", "rb").read()).decode()
    req = urllib.request.Request(
        url, data=json.dumps({"image_b64": b64}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        out = json.loads(resp.read())
    print(json.dumps(out, indent=1, ensure_ascii=False)[:800])
