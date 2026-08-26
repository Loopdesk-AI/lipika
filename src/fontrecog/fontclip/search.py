"""P4 fontclip-indic: family index builder + text->font searcher.

Index = one L2-normalized CLIP embedding per (family, script) from the
deterministic render used by the P3 gates, stored as npz alongside family
metadata. The searcher embeds a text query and max-pools per family
(optionally script-filtered).

Build (GPU, via modal_fontclip.py::index):
  python -m fontrecog.fontclip.search build --ckpt runs/fontclip/fc-v2/best

Query (CPU is fine):
  python -m fontrecog.fontclip.search query "a heavy round Devanagari font"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_MODEL = "openai/clip-vit-large-patch14"


def build_index(ckpt: str | None, model_id: str, records: Path,
                attributes: Path, out: Path) -> None:
    import numpy as np
    import pandas as pd

    from fontrecog.fontclip.eval_gates import Embedder, render_fixed

    emb = Embedder(ckpt, model_id)
    recs = json.loads(records.read_text())
    fam_attrs = json.loads(attributes.read_text())
    all_recs = recs["train"] + recs["val"]

    wc_map: dict[str, int] = {}
    mpath = records.parent.parent / "manifest" / "fonts_manifest.csv"
    if mpath.exists():
        mdf = pd.read_csv(mpath).fillna("")
        wcs = pd.to_numeric(mdf["weight_class"], errors="coerce").fillna(400)
        wc_map = dict(zip(mdf["file"], wcs.astype(int)))

    from collections import defaultdict
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for r in all_recs:
        by_fam[r["family"]].append(r)

    def pick_files(rs: list[dict]) -> list[tuple[str, dict]]:
        def wc(rec):
            return wc_map.get(rec["file"], 400)
        plain = [r for r in rs if "Italic" not in r["file"]] or rs
        rep = min(plain, key=lambda r: ("wght" in r["file"],
                                        abs(wc(r) - 400)))
        heavy = max(plain, key=wc)
        light = min(plain, key=wc)
        out = [("rep", rep)]
        if heavy["file"] != rep["file"]:
            out.append(("heavy", heavy))
        if light["file"] != rep["file"] and light["file"] != heavy["file"]:
            out.append(("light", light))
        return out

    families, scripts, roles, imgs = [], [], [], []
    for fam in sorted(by_fam):
        for role, r in pick_files(by_fam[fam]):
            for s in r["scripts"]:
                im = render_fixed(r["file"], r["encoding"], s)
                if im is not None:
                    families.append(fam)
                    scripts.append(s)
                    roles.append(role)
                    imgs.append(im)
    E = emb.images(imgs).cpu().numpy().astype("float32")
    meta = {f: {"attrs": fam_attrs.get(f, {}),
                "files": {role: r["file"]
                          for role, r in pick_files(by_fam[f])},
                "legacy": any(r["encoding"] != "unicode"
                              for r in by_fam[f]),
                "encoding": next((r["encoding"] for r in by_fam[f]
                                  if r["encoding"] != "unicode"), None),
                "scripts": sorted({s for r in by_fam[f]
                                   for s in r["scripts"]})}
            for f in sorted(by_fam)}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, embeddings=E,
        families=np.array(families), scripts=np.array(scripts),
        roles=np.array(roles),
        meta=np.frombuffer(
            json.dumps({"model_id": model_id, "ckpt": ckpt or "",
                        "families": meta}).encode(), dtype=np.uint8))
    print(f"index: {len(families)} entries, {len(by_fam)} families -> {out}")


class FontClipSearcher:
    """Text -> ranked font families over the prebuilt index."""

    def __init__(self, index_path: Path, ckpt: str | None = None,
                 model_id: str | None = None, device: str = "cpu"):
        import numpy as np
        import torch
        from transformers import CLIPModel, CLIPTokenizerFast

        z = np.load(index_path)
        self.E = torch.from_numpy(z["embeddings"])
        self.families = [str(x) for x in z["families"]]
        self.scripts = [str(x) for x in z["scripts"]]
        self.roles = ([str(x) for x in z["roles"]]
                      if "roles" in z else ["rep"] * len(self.families))
        info = json.loads(z["meta"].tobytes().decode())
        self.meta = info["families"]
        model_id = model_id or info["model_id"]
        ckpt = ckpt if ckpt is not None else (info["ckpt"] or None)
        self.device = device
        model = CLIPModel.from_pretrained(model_id,
                                          torch_dtype=torch.float32)
        if ckpt:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ckpt)
            model = model.merge_and_unload()
        self.model = model.to(device).eval()
        self.tok = CLIPTokenizerFast.from_pretrained(model_id)

    def search(self, query: str, k: int = 10,
               script: str | None = None,
               include_legacy: bool = False) -> list[dict]:
        """Legacy (non-Unicode 90s DTP) families are opt-in: they are
        numerous (100+ Kruti Dev/DevLys variants) and flood stylistic
        queries when included by default."""
        return self.search_with_stats(query, k, script,
                                      include_legacy)["results"]

    def search_with_stats(self, query: str, k: int = 10,
                          script: str | None = None,
                          include_legacy: bool = False) -> dict:
        """Like search(), plus how many families were in the filtered
        candidate pool ({"results", "n_candidates", "n_shown"})."""
        import torch
        import torch.nn.functional as F

        tok = self.tok([query], padding=True, truncation=True,
                       max_length=77, return_tensors="pt").to(self.device)
        with torch.no_grad():
            q = F.normalize(self.model.get_text_features(**tok).float(),
                            dim=-1)[0]
        sims = (self.E @ q).tolist()
        best: dict[str, tuple[float, str, str]] = {}
        for i, s in enumerate(sims):
            if script and self.scripts[i] != script:
                continue
            fam = self.families[i]
            if not include_legacy and self.meta[fam].get("legacy"):
                continue
            if fam not in best or s > best[fam][0]:
                best[fam] = (s, self.scripts[i], self.roles[i])
        ranked = sorted(best.items(), key=lambda x: -x[1][0])[:k]
        results = [{"family": f, "score": round(s, 4),
                    "matched_script": sc, "matched_face": role,
                    "scripts": self.meta[f]["scripts"]}
                   for f, (s, sc, role) in ranked]
        return {"results": results, "n_candidates": len(best),
                "n_shown": len(results)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["build", "query"])
    ap.add_argument("text", nargs="?", default="")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--records", type=Path,
                    default=Path("data/fontclip/records.json"))
    ap.add_argument("--attributes", type=Path,
                    default=Path("data/fontclip/attributes.json"))
    ap.add_argument("--index", type=Path,
                    default=Path("data/fontclip/index.npz"))
    ap.add_argument("--script", default=None)
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()
    if args.cmd == "build":
        build_index(args.ckpt, args.model_id, args.records,
                    args.attributes, args.index)
    else:
        s = FontClipSearcher(args.index)
        for r in s.search(args.text, k=args.k, script=args.script):
            print(f"  {r['score']:.4f}  {r['family']}"
                  f"  [{r['matched_script']}]")


if __name__ == "__main__":
    main()
