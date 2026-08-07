# Lipika examples

Two ways to use Lipika in your app:

| Script | What it shows | Needs |
|---|---|---|
| [`quickstart.py`](quickstart.py) | Local inference — weights auto-download from HF Hub | `pip install lipika` |
| [`hosted_api.py`](hosted_api.py) | Free hosted API — call the HF Space, no model download | `pip install gradio_client` |

```bash
pip install lipika
python examples/quickstart.py examples/hindi_sample.png

pip install gradio_client
python examples/hosted_api.py examples/tamil_sample.png
```

The sample images are synthetic renders of OFL-licensed fonts
(Tiro Devanagari Hindi, Mukta Malar) from the
[lipika-eval](https://huggingface.co/datasets/loopdesk-ai/lipika-eval) benchmark.
