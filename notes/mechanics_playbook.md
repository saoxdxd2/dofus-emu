# Mechanics playbook — how the losses actually get fixed

Boss knowledge lives in: `data/papycha/` (user zip + `level_200_mechanics.json`
+ `level_170_190_mechanics.json` + `level_150_160_mechanics.json`
+ `level_100_140_mechanics.json`),
`dofus-network/data/game_graph/boss_mechanics_200.json` (11/12 id-mapped),
`boss_mechanics_170_190.json` (14/14 id-mapped),
`boss_mechanics_150_160.json` (6/6 id-mapped),
`boss_mechanics_100_140.json` (13/13 id-mapped),
`boss_mechanics.jsonl` (scraped low-level dungeon guides),
`papycha_boss_map.json` (88/91 directory bosses → monster ids via the live FR table).
FR↔EN bridge: `recon/static/raw/class_Monsters_fr.json`, `class_Spells_fr.json`
(`/data/map` accepts `{"class": X, "lang": "fr"}`).

## 1. My current blockers are archimonsters, not condition bosses

Autopsy (production model, sram_real): 68/187 mobs never beaten, 46 boss-flagged.
Those are Ocre-quest archimonsters (L'éternelle moisson). No hidden conditions —
their kits explain every loss:

| Boss (id) | Wall | Numbers from its own kit | Counter |
|---|---|---|---|
| Chamdblé le Cultivé / Spimushuaia (2426) | sustain | heal 31–35 every 2 turns + steal 21–25 | >40 dmg/turn focused on the boss, both casts, every turn; 1v1 duel boards teach it |
| Pissdane l'Insipide / Dandel (2348) | sustain | heal 16–20 ×2/turn (3 AP each) + 13–18 earth | same burst arithmetic; kill before the second heal cycle |
| Nelvin le Boulet / Nebuchadnezzar (2539) | burst + debuff | −1 AP at range 3–4 (4 casts/turn), +100 power & −6 damage taken for 2 turns | kite outside range 4; burst outside the buff window |
| Scarouarze l'Epopée / Scarabreef (2282) | summons | summon every turn (6 AP) | kill-order: clear or race; focused packs show the snowball |
| Nipul (391) | near-win | enemy at 6% HP | kill-secure endgame behavior, more boards at that tier |

Training actions: duel packs (sustain), focused per-boss packs (summons/debuff),
more attempts at the same tier (near-wins). No secret condition needed for these.

## 2. Condition bosses (the lvl-200 library) — one mechanic, many forms

All 12 start Invulnérable. The removal conditions reduce to a small taxonomy:

- **Melee-debuff per player** — Glourséleste: each dealer melee-hits, first hit no damage.
- **Hit-count + glyph** — Damadrya: 6 hits (last 3 in blue glyph), 7th in melee, Protection Phasique on everyone.
- **Elemental positioning cycle** — Âme en fusion: end turn within 2 PO of the matching heart on swap turns.
- **Turn-parity teleport** — Comte Harebourg: attack on even turns to force the swap.
- **Dual gauges** — Hanshi/Shihan: Wukin/Wukang 10 makes the OTHER vulnerable; never let one die invulnerable.
- **Chain push** — Missiz Frizz: congère/Liberation chain pushes only (direct push heals monsters, kills players).
- **Pushback damage** — Nileza: must take pushback damage, no ranged hit first (Ovagodra swaps).
- **Push ally into boss** — Klime: ally pushed INTO Klime, not the reverse.
- **Resonance placement** — Katamashii: line/diagonal Résonance from each monster, no Dissonance.
- **Summon kill-window** — Sylargh: kill resurrected summon 5–10 PO away, everyone below 90% HP.
- **Shushboul control** — Ul'Khan: melee explosion removes invuln; melee own-element hit to control.
- **Resistance-strip by its own summons** — Délégoule: Pesanteur to prevent the swap; Groulme Serviss hit him for −70%/−35%.

Level 170–190 bracket adds (14/14 id-mapped in `boss_mechanics_170_190.json`):
- **Allied-summon debuff** — Kolosso (2986): only your summon makes him vulnerable.
- **Same-turn paired condition** — Tengu Givrefoux (2967): weapon-hit a Yomi aligned
  AND place a Yokaï diagonal in the same turn → 4-turn window (shared with Fuji 3234).
- **Same-turn dual kill + proximity cycle** — Grasmera/Grozilla (3143/3628): kill both
  on the same turn or Fission; within 2 PO on turns 6,11,16... or Apocalypse.
- **Timed lantern chain** — Founoroshi (3954): lantern bombs apply feu → 1-turn windows;
  Sacrieur swaps before detonation, erosion between windows.
- **Resurrected-kill-in-melee** — Grolloum (2942): kill the resurrected mob next to him;
  MP removal is forbidden (+8000 fixed resists).
- **Element-summon order + all-act-same-turn** — Kralamoure Géant (423): T1 Water → T2 Fire
  → T3 Earth → T4 Air; Primaire OSes a summon, others melee-hit, same turn.
- **Interceptor bodyguard** — Tanukouï San (3990): Général de terre cuite intercepts all
  damage; immobilize it, kill Lolojiki/Shinibaru first. Roi Skaille (3671/4343): 2-PO
  intercept glyph (Crocortisone).
- **Heal-on-hit toggle** — Ougah (1159): Hallucination heals 5000/hit → unbewitch or STOP
  attacking while active.
- **Phase + wipe timer** — Nagate (3944): AoE her crew below 60% HP, then burst before
  the 7-turn tsunami; each Phase-2 kill feeds her +100 damage.
- **No-invuln but mechanic-heavy** — Korriandre (2968): never start/end on mushroom
  glyphs, kill him first; Bworker (478): kite 1 PO, Air burst; Père Fwetar (1194/4185):
  push into a corner, never remove MP, clear Poutchs.

Level 150–160 bracket adds (6/6 id-mapped in `boss_mechanics_150_160.json`):
- **Element-pair + checkerboard glyphs** — Kimbo (1045): 400% res; choose Earth/Water
  or Fire/Air; Disciple glyphs odd/even checkerboard, glyph start = OS; Kimbo must
  start its turn on a glyph while you never do.
- **Push-player-against-boss** — Obsidiantre (2924): push a PLAYER against it
  (summons don't work); Pougnette explodes T6 killing anyone >8 PO — keep it close.
- **Offensive glyph amplifier** — Zombrute (3772): water glyph = damage taken ×150%;
  push HIM into it; killing Répit Temporaire monsters drains the glyph.
- **MP-removal inversion on a summon** — Ben le Ripate (2877/3632): REMOVE MP from
  the Hamrack so it GAINS MP, it walks into melee and explodes → 5-turn window;
  anyone within 2 PO dies; trigger within 2 turns or it explodes for nothing.
- **Summon-adjacency resistance-strip** — Sphincter Cell (943): turtles apply -200%
  res in their element on 4 adjacent cells for 2 turns; stand 2 PO with the matching
  turtle adjacent to both you and the boss; corner him around Raccourci's 2-turn CD.
- **Transformation punishment** — Minotot (827): melee allies become Tofu (0 AP/MP
  3 turns, unbewitchable); clear adds at range, kill Minotot last.

Level 100–140 bracket adds (13/13 id-mapped in `boss_mechanics_100_140.json`;
skipped no-mechanic bosses: Chêne Mou, Blop Multicolore Royal, Crocabulia,
Minotoror, Tofu Royal, Jorbak; not yet fetched: Meulou, Koulosse, Moon, Halouine):
- **Heal-an-ally-in-melee trigger** — Mansot Royal (2848): heal an ALLY (not a
  summon) in his melee → 6 turns vulnerable; Mamansot re-summons restore invuln.
- **Single-element vulnerability quartet** — Tynrils (1072/1085/1086/1087): each
  200% res in all but one element, -1500% strip in theirs; teleport + full-heal
  between each other; keep all 4 >6 cells apart.
- **Summon-counter state machine** — Kanigroula (3774): two Garderie summons
  alive at her turn start (Occupée→Debordée) → 4-turn window; Soumission
  summons dying early resets it.
- **Reflection punish window** — Maître Corbac (289): 3-turn full damage
  reflection on T1 — correct play is NOT attacking.
- **AP-spend = death toggle** — Dragon Cochon (113): Étourderie mortelle kills
  on any AP spent (pass turn or unbewitch).
- **AP-threshold resistance gate** — Silf le Rasboul (1071): AP-removal attempts
  PUSH him toward 14 AP → Hololole strips 50% res per same-element hit.
- **Push-without-collision + line-kill** — Royalmouth (2854): free-cell push →
  1-turn window, but collision damage kills ALL enemies aligned with him.
- **Melee-invuln + pushback-strip** — Gardien Crakillian (3794): -5000 flat,
  invulnerable in melee, each pushback instance −5% res; MP removal stops his
  infinite +200 Puissance stacking.
- **Heal-punishment pair** — Rat Blanc (940): Rascasse punishes repeated same
  element (+50% res/3 turns), Peste Blanche unbewitches if healed; Rat Noir
  (939): Peste Noire punishes healing, Kackitu lethal in melee.
- **Instant-kill zones** — Papa Nowel (872/4189): melee OS + line pull, weak to
  neutre/terre; Hell Mina (4318/4649) vulnerable T1 but Ralliement scales with
  alive Filature allies — kill Gargantûl first.
- **Feed-the-summon inversion** — Skeunk (780) room 2: feed Poupée Affamée to
  8 AP (+1 per swallowed summon) so it can be killed at all.

Universal counters that recur: kill-order (shielder/healer/summoner first),
glyph discipline (never end turn inside), range bands (kite melee bosses >3 cells),
vulnerability-window burst (hold AP for the window), erosion vs missing-HP scaling.

## 3. Env support matrix (what sim can and cannot teach)

Modeled today: damage/dice, heal, steal, AP/MP deltas, push, kill effects,
summon bodies/HP/damage, durations column, resists, power.
NOT modeled: invulnerability states + vulnerability windows, glyphs (zones),
shields/damage reduction, reflect, teleport/swap, invisibility targeting,
erosion (max-HP reduction), chain-push, turn-parity effects, per-player debuff
marks (Résonance/Phasique/Wukin gauges), pushback-into-obstacle lethal damage.

Consequences:
- Archimonster counters are learnable NOW (their kits are inside modeled effects,
  except Nelvin's damage-reduction buff and invisibility users).
- Condition bosses CANNOT be beaten in sim until their condition exists in the
  env. Training against a boss whose invulnerability is not modeled teaches
  fiction — and sim wins would not transfer live.
- Implementation order for env fidelity (when we take on condition bosses):
  1) vulnerability windows + per-boss condition hooks (the whole taxonomy above
     is one state flag + per-boss condition function);
  2) glyphs as zones with end-turn triggers;
  3) shields/damage reduction + reflect;
  4) teleport/swap + invisibility targeting;
  5) erosion + missing-HP scaling (several kits scale on it);
  6) pushback-into-obstacle lethal damage.
  Each mechanic verified against live fight logs before training on it.

## 4. Low-level dungeon guides already harvested (examples)

- Tournesol Affamé (799, Fields): melee-only → kite >3 cells; clear starting
  adds first, then boss; summons snowball if ignored.
- Belladone (4227): glyph around herself (end-turn damage) + range-5 lifesteal,
  tends to flee; kill Marbmure FIRST (turn-1 30-shield on all monsters).
- Mob l'Éponge, Ploup Azuré, Bworkette, Scarabosse Doré, Mucane: mechanics text in
  `boss_mechanics.jsonl` (scraper: `tools/scrape_papycha_mechanics.py`).

## 5. Pipeline for the remaining brackets (user is supplying them)

Per bracket: structure into `data/papycha/level_<X>_mechanics.json` (same schema
as level_200), map ids via the FR table (exact → contains → manual note, never
invent an id), then per boss: condition → env hook + focused pack definition.
The shared-metadata channel later encodes exactly this taxonomy (condition type,
glyph presence, summon kit, sustain rate) so a counter learned on one boss
transfers to every boss with the same condition shape.
