"""Lipika quickstart: local inference with weights from the HF Hub.

    pip install lipika
    python examples/quickstart.py examples/hindi_sample.png
"""
import sys

from PIL import Image

from fontrecog.infer.predictor import Predictor

image_path = sys.argv[1] if len(sys.argv) > 1 else "examples/hindi_sample.png"

# First call downloads ~140MB (weights + retrieval index + font table) to the
# HF cache; later calls are instant. Runs on CPU, CUDA, or Apple MPS.
predictor = Predictor.from_pretrained("loopdesk-ai/lipika")

result = predictor.predict(Image.open(image_path))

print(f"script : {result['script']}  ({result['script_confidence']:.1%})")
print(f"quality: {result['match_quality']}"
      + ("  ⚠ possibly not in the 563-family catalog" if result["uncertain"] else ""))
print()
for i, p in enumerate(result["predictions"][:5], 1):
    style = f"w{p['weight']}" + (" italic" if p["italic"] else "")
    print(f"{i}. {p['family']:<28} {p['confidence']:6.1%}  {style}")
    if p.get("woff2_url"):
        print(f"   webfont: {p['woff2_url']}")

nearest = result["retrieval"]["nearest"][:3]
print("\nvisually nearest:",
      " · ".join(f"{n['family']} {n['similarity']:.2f}" for n in nearest))
