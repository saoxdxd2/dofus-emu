# Papycha.fr — Complete Boss & Dungeon Directory

- **Source:** https://papycha.fr/donjons/
- **Total Entries:** 91 bosses across dungeons (`82`), lairs (`8`), and temples (`1`)

## Level Bracket Breakdown

| Bracket | Count | Files |
|---|---|---|
| 1–50 | 17 | `by_level_bracket/niv_001_050.json`, `by_level_bracket/niv_001_050.md` |
| 51–100 | 25 | `by_level_bracket/niv_051_100.json`, `by_level_bracket/niv_051_100.md` |
| 101–150 | 19 | `by_level_bracket/niv_101_150.json`, `by_level_bracket/niv_101_150.md` |
| 151–199 | 18 | `by_level_bracket/niv_151_199.json`, `by_level_bracket/niv_151_199.md` |
| 200 | 12 | `by_level_bracket/niv_200.json`, `by_level_bracket/niv_200.md` |

## Included Files

- `bosses.json` — Full structured dataset of all 91 bosses and dungeons.
- `bosses.csv` — UTF-8 (with BOM) spreadsheet-ready table for Excel or Google Sheets.
- `index.html` — Offline searchable and filterable HTML directory.
- `by_level_bracket/` — JSON and Markdown tables split by level range.

## Scope Note

This archive contains the complete directory metadata (boss name, dungeon/lair name, type, level, and zone) extracted from `https://papycha.fr/donjons/` (plus the direct guide link `https://papycha.fr/boss-ulkhan/` for Ul'Khan). Individual guide pages (room compositions, monster spells, invulnerability mechanics, and walkthroughs) were not scraped because outbound network access is disabled in the generation environment.
