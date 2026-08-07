"""Lipika hosted API: call the free HF Space — no model download, no GPU.

    pip install gradio_client
    python examples/hosted_api.py examples/tamil_sample.png

The Space runs the same open model (loopdesk-ai/lipika) on Hugging Face CPU
hardware. Fine for prototypes and low-volume apps; for production traffic,
run the model yourself with `pip install lipika` (see quickstart.py).
"""
import sys

from gradio_client import Client, handle_file

image_path = sys.argv[1] if len(sys.argv) > 1 else "examples/tamil_sample.png"

client = Client("anilpai/lipika-demo")
_, result = client.predict(handle_file(image_path), api_name="/recognize")

print(f"script : {result['script']}  ({result['script_confidence']:.1%})")
for i, p in enumerate(result["predictions"][:5], 1):
    style = f"w{p['weight']}" + (" italic" if p["italic"] else "")
    print(f"{i}. {p['family']:<28} {p['confidence']:6.1%}  {style}")
    if p.get("woff2_url"):
        print(f"   webfont: {p['woff2_url']}")
