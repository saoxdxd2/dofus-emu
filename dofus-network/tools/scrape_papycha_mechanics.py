"""Harvest papycha.fr dungeon mechanics for the mapped boss directory.

For each entry in data/game_graph/papycha_boss_map.json (built from the user's
papycha_bosses.zip + the live FR monster table), find the guide page via the
site search, extract the "Mécanique du donjon" section, and write one JSONL row
per boss: monster ids, EN/FR names, level, guide URL, mechanics text.

Run: python3 tools/scrape_papycha_mechanics.py --bracket 1-50
"""
from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
OUT = ROOT / "data/game_graph/boss_mechanics.jsonl"


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=45) as resp:
        return resp.read().decode("utf-8", "replace")


def page_text(raw: str) -> str:
    m = re.search(r"<main[^>]*>(.*?)</main>", raw, re.S)
    body = m.group(1) if m else raw
    body = re.sub(r"<script.*?</script>", "", body, flags=re.S)
    text = html.unescape(re.sub(r"<[^>]+>", " ", body))
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text)


def mechanics_section(text: str) -> str:
    m = re.search(r"Mécanique du donjon\s*(.*?)(?:Les succès|Papycha remercie|Dernière mise à jour)",
                  text, re.S)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    return ""


def find_guide(dungeon: str) -> str:
    q = re.sub(r"^\[(Donjon|Tanière|Raid)\]\s*", "", dungeon)
    url = "https://papycha.fr/?s=" + urllib.parse.quote(q)
    raw = fetch(url)
    m = re.search(r"<main[^>]*>(.*?)</main>", raw, re.S)
    body = m.group(1) if m else raw
    for href in re.findall(r'href="(https://papycha\.fr/[^"]+)"', body):
        if re.search(r"/(donjon|taniere|boss|raid|quete)-", href) and "?" not in href:
                return href
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bracket", default="", help="level range filter, e.g. 1-50")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()

    bosses = json.loads((ROOT / "data/game_graph/papycha_boss_map.json").read_text(encoding="utf-8"))
    if args.bracket:
        lo, hi = (int(x) for x in args.bracket.split("-"))
        bosses = [b for b in bosses if lo <= int(b["level"]) <= hi]
    if args.limit:
        bosses = bosses[: args.limit]

    rows = []
    for b in bosses:
        row = dict(b)
        try:
            url = find_guide(b["dungeon"])
            row["guide_url"] = url
            if url:
                text = page_text(fetch(url))
                row["mechanics"] = mechanics_section(text)
            else:
                row["mechanics"] = ""
        except Exception as e:
            row["guide_url"] = ""
            row["mechanics"] = ""
            row["error"] = str(e)[:200]
        rows.append(row)
        print(f"{b['papycha_boss']:28s} -> {row.get('guide_url') or 'NO GUIDE'} "
              f"({len(row['mechanics'])} chars)", flush=True)
        time.sleep(args.sleep)

    with OUT.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("appended", len(rows), "rows to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
