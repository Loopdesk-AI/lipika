"""P0b fusion: programmatic + 2 VLM passes -> attributes.json.

Rules (plan §4.4):
- deterministic attrs (weight/width/mono/slanted/serif-class) take the
  programmatic value when present;
- measured stroke contrast (contrast.json) clamps high-contrast/monolinear
  when the ratio leaves the neutral band, and caps the opposing attr;
- everything else = mean of the two VLM passes;
- programmatic category priors act as soft floors (final >= prior - 15);
- families where |vlm_mean - programmatic| > 40 on a deterministic attr are
  logged to disagreements.json for manual review.

NOTE (P0b finding, 2026-08-25): most deterministic "disagreements" are
family-range vs specimen mismatches — programmatic heavy=80 means the
FAMILY reaches wght 800 while the VLM scored the Regular-weight specimen
it saw (correctly low). Therefore attributes.json carries family-level
values, and P1 pair generation MUST override heavy/thin/condensed/wide/
slanted per rendered FILE from that file's weight_class/width_class/
is_italic (the G4 bold-above-light gate depends on this).

Usage:
  python -m fontrecog.fontclip.fuse --vlm0 /tmp/vlm_pass0.json --vlm1 /tmp/vlm_pass1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prog", type=Path,
                    default=Path("data/fontclip/attr_programmatic.json"))
    ap.add_argument("--vlm0", type=Path, required=True, nargs="+",
                    help="pass-0 JSON(s); later files add/override attrs")
    ap.add_argument("--vlm1", type=Path, required=True, nargs="+")
    ap.add_argument("--vocab", type=Path,
                    default=Path("data/fontclip/vocab.json"))
    ap.add_argument("--density", type=Path,
                    default=Path("data/fontclip/density.json"))
    ap.add_argument("--contrast", type=Path,
                    default=Path("data/fontclip/contrast.json"))
    ap.add_argument("--out", type=Path, default=Path("data/fontclip"))
    args = ap.parse_args()

    def load_merge(paths: list[Path]) -> dict:
        out: dict[str, dict] = {}
        for p in paths:
            for fam, scores in json.loads(p.read_text()).items():
                out.setdefault(fam, {}).update(scores)
        return out

    prog_doc = json.loads(args.prog.read_text())
    prog = prog_doc["families"]
    det = set(prog_doc["deterministic"])
    v0 = load_merge(args.vlm0)
    v1 = load_merge(args.vlm1)
    names = [a["name"] for a in
             json.loads(args.vocab.read_text())["attributes"]]
    dens = (json.loads(args.density.read_text())
            if args.density.exists() else {})
    contrast = (json.loads(args.contrast.read_text())
                if args.contrast.exists() else {})

    def heavy_floor(fam: str) -> int:
        # measured line-ink density -> heavy floor (Modak-class rescue:
        # single-weight blacks carry weight_class 400 and fool the VLM).
        # Calibrated on the 595: p90 0.31, p99 0.43, max 0.57.
        d = dens.get(fam, 0.0)
        if d >= 0.43:
            return 90
        if d >= 0.35:
            return 75
        if d >= 0.31:
            return 65
        return 0

    fused: dict[str, dict[str, int]] = {}
    disagreements: list[dict] = []
    for fam in sorted(set(v0) | set(prog)):
        s: dict[str, int] = {}
        pv = prog.get(fam, {})
        a0, a1 = v0.get(fam, {}), v1.get(fam, {})
        for n in names:
            vlm = None
            if n in a0 and n in a1:
                vlm = (a0[n] + a1[n]) / 2
            elif n in a0 or n in a1:
                vlm = a0.get(n, a1.get(n))
            if n in det and n in pv:
                s[n] = pv[n]
                if vlm is not None and abs(vlm - pv[n]) > 40:
                    disagreements.append(
                        {"family": fam, "attr": n,
                         "programmatic": pv[n], "vlm": round(vlm)})
            elif vlm is not None:
                val = vlm
                if n in pv:  # soft floor from category prior
                    val = max(val, pv[n] - 15)
                s[n] = round(val)
            elif n in pv:
                s[n] = pv[n]
            else:
                s[n] = 0 if n == "monospace" else 50
        s["heavy"] = max(s.get("heavy", 0), heavy_floor(fam))
        # measured stroke contrast clamps its two attrs (neutral band =
        # no key = VLM keeps the call) and caps the opposing attr
        c = contrast.get(fam, {})
        for n, other in (("high-contrast", "monolinear"),
                         ("monolinear", "high-contrast")):
            if n in c:
                if n in s and abs(s[n] - c[n]) > 40:
                    disagreements.append(
                        {"family": fam, "attr": n, "measured": c[n],
                         "fused_before": s[n]})
                s[n] = c[n]
                if other not in c:
                    s[other] = min(s.get(other, 50), 100 - c[n])
        fused[fam] = s

    (args.out / "attributes.json").write_text(
        json.dumps(fused, ensure_ascii=False))
    (args.out / "disagreements.json").write_text(
        json.dumps(disagreements, ensure_ascii=False, indent=1))
    print(f"fused {len(fused)} families -> {args.out / 'attributes.json'}; "
          f"{len(disagreements)} deterministic disagreements "
          f"({100 * len(disagreements) / (len(fused) * len(det)):.1f}%)")


if __name__ == "__main__":
    main()
