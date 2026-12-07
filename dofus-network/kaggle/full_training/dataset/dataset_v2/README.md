# dataset_v2 — coverage report

Built by tools/build_dataset_v2.py from client static data + live overlay.

## Counts
{
  "entities_monsters": 2540,
  "entities_npcs": 3200,
  "entities_breeds": 15,
  "entities_spells": 7588,
  "entities_items": 13688,
  "maps": 2708,
  "edges": 20286,
  "quests": 3552,
  "fight_turns": 1234
}

## Map graph
- maps: 2708 (2700 with flagged `c` exits, rest interior/no-flag)
- edges: 20286 by kind {'flagged_exit': 9446, 'neighbour_only': 10830, 'door_interactive': 6, 'walked_crossing': 1, 'boat': 3}
- live-verified edges: 27 (source=live_session_2026-12-07)

## Gaps (verified live, this session)
- Interior maps (training hall complex, inn rooms, boat hall): no `c` flags
  anywhere in cache or CDN data; exits are door interactives only.
- Neighbour ids exist for maps with no server exit (decorative): east of
  145490946, south of dock 145490947, west of 145489921 (quest-gated).
- Quest activation is server-side prerequisite+level gated (4258 needs
  level 25); static quest graph carries optimalLevel per step.
- Fight labels: hall dummy scaling (static grade life_points 50000 for
  monster 494) vs estimate-side 100 -- hall fights flagged via map_id
  146801664 in outcomes; surrenders identifiable by fight_id in README
  notes (Addenda 62-76).
- Multi-class behaviour: live data is one Sram; sim generation needed for
  other classes (Sacrier tank/heal terms cannot be learned from live data).
