"""Phase 2: fetch running text per script from Wikipedia article intros.

Random-article intro extracts via the MediaWiki API (batched, cached,
deduped by pageid) until a per-script character budget is met. Small wikis
(sat, mni) simply yield what they have. Raw text lands in
`data/corpus/raw/<lang>.jsonl` so re-runs only top up.

Usage:
  python -m fontrecog.data.fetch_text_corpus [--budget 500000] [--langs hi,ta]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

from fontrecog.data.constants import (
    HTTP_USER_AGENT,
    SCRIPT_WIKI_LANGS,
    WIKI_API_URL,
)

RAW_DIR = Path("data/corpus/raw")
BATCH = 20          # random intros per API request (TextExtracts exintro max)
MAX_REQUESTS = 200  # per-language hard cap (protects small wikis from loops)
SLEEP_S = 0.8       # politeness delay between requests (shared per-IP limit)
MAX_RETRIES = 6


def _load_cache(path: Path) -> tuple[set[int], int]:
    seen: set[int] = set()
    chars = 0
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen.add(rec["pageid"])
            chars += len(rec["extract"])
    return seen, chars


def _get_with_backoff(session: requests.Session, url: str, params: dict) -> requests.Response:
    """GET honoring Retry-After on 429/503 (Wikimedia limits are per-IP)."""
    for attempt in range(MAX_RETRIES):
        resp = session.get(url, params=params, timeout=30)
        if resp.status_code not in (429, 503):
            resp.raise_for_status()
            return resp
        wait = float(resp.headers.get("Retry-After", 2 ** (attempt + 1)))
        time.sleep(min(wait, 60))
    resp.raise_for_status()
    return resp


def fetch_lang(lang: str, budget: int) -> dict:
    """Top up one wiki's cache until `budget` extract-chars are stored."""
    out_path = RAW_DIR / f"{lang}.jsonl"
    seen, chars = _load_cache(out_path)
    session = requests.Session()
    session.headers["User-Agent"] = HTTP_USER_AGENT
    params = {
        "action": "query",
        "format": "json",
        "generator": "random",
        "grnnamespace": 0,
        "grnlimit": BATCH,
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "exlimit": "max",
    }
    requests_made = 0
    stale_rounds = 0
    with out_path.open("a", encoding="utf-8") as fh:
        while chars < budget and requests_made < MAX_REQUESTS:
            resp = _get_with_backoff(session, WIKI_API_URL.format(lang=lang), params)
            requests_made += 1
            pages = resp.json().get("query", {}).get("pages", {})
            new = 0
            for page in pages.values():
                pid = page.get("pageid")
                text = (page.get("extract") or "").strip()
                if not pid or pid in seen or len(text) < 40:
                    continue
                seen.add(pid)
                chars += len(text)
                new += 1
                fh.write(json.dumps(
                    {"pageid": pid, "title": page.get("title", ""), "extract": text},
                    ensure_ascii=False) + "\n")
            # Small wikis start returning only already-seen pages — stop early.
            stale_rounds = stale_rounds + 1 if new == 0 else 0
            if stale_rounds >= 5:
                break
            time.sleep(SLEEP_S)
    return {"lang": lang, "pages": len(seen), "chars": chars, "requests": requests_made}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=500_000,
                        help="target extract chars per language")
    parser.add_argument("--langs", type=str, default="",
                        help="comma list; default = all corpus languages")
    args = parser.parse_args()

    langs = (
        [l for l in args.langs.split(",") if l]
        if args.langs
        else sorted({l for langs in SCRIPT_WIKI_LANGS.values() for l in langs})
    )
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    # Serial: Wikimedia rate limits are per client IP across ALL wikis, so
    # parallel workers just trip 429s (observed empirically).
    for lang in langs:
        try:
            res = fetch_lang(lang, args.budget)
        except Exception as exc:
            res = {"lang": lang, "error": str(exc)[:200]}
        results.append(res)
        print(res)

    (RAW_DIR / "fetch_report.json").write_text(
        json.dumps(sorted(results, key=lambda r: r["lang"]), indent=1, ensure_ascii=False))
    print(f"\nreport: {RAW_DIR / 'fetch_report.json'}")


if __name__ == "__main__":
    main()
