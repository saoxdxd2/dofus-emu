"""Invisibility (effect 150) per invisspec REPORT.md §1.5 (w49-invisimpl).

Semantics as built (v1 decisions on the server-only sub-rules U-I1/U-I2/
U-I3/U-I6/U-I7, each documented at the arm/gate sites in env.py):
  * dedicated presence-gated `invis_rounds`/`invis_level` pool (erosion
    precedent); no `spell_invis_duration` table (and no effect-150 row
    on the state_add slot) -> no keys, no gates, legacy bit-identical;
  * arming on a legal cast onto the cast target, from the carried
    `spell_invis_duration` column verbatim (-1 permanent) or, absent
    that column, from a 150 on the state_add bookkeeping slot with
    `spell_state_duration` falling back to `spell_duration`;
  * viewer-relative gates: invisible enemies (rounds != 0, permanent
    -1 included) untargetable by enemy spells in masks + step legality
    (both twins), no movement/slide/LoS/teleport-landing occupation;
    invisible teammates block and stay targetable;
  * holder-acted tick (the shipped-pool anchor, U-I6), permanent -1
    never expires, death clears, casting never reveals (U-I1/U-I7),
    level is always 1 INVISIBLE (U-I2: DETECTED never emitted yet),
    zones/glyphs/traps unchanged (U-I3), obs physics-only (no width).
"""
from __future__ import annotations

import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import Config, action_masks, initial_state, step

PASS3 = 3  # pass index in the 3-spell pairwise fixtures


def V(state, key):
    return np.asarray(state[key])


# ---------------------------------------------------------------- pairwise

def pairwise(dur=2.0, seq=False, invis_table=True, first_team=1):
    """2v2 legacy-scalar board. Slots 0-1 team 0, slots 2-3 team 1.
    Spells: 0 damage 10 (hostile), 1 invisibility self-buff (ally,
    duration `dur`), 2 heal 15 (ally); all cost 3 AP, AP bar 12."""
    cfg = Config(allies=2, enemies=2, spells=3, max_rounds=8, max_dist=12,
                 casts_per_turn=4, sequential_casts=seq)
    n = 4
    spec = {
        "hp": XP.asarray([[200.0] * n]),
        "max_hp": XP.asarray([[200.0] * n]),
        "ap_max": XP.asarray([[12.0] * n]),
        "mp_max": XP.asarray([[3.0] * n]),
        "power": XP.zeros((1, n)),
        "res": XP.zeros((1, n, 5)),
        "dist": XP.asarray([[3.0] * n]),
        "initiative": XP.asarray([[0.0] * n]),
        "alive": XP.asarray([[True] * n]),
        "first_team": XP.asarray([first_team], dtype="int32"),
    }

    def col(vals):
        arr = np.zeros((1, n, 3), np.float32)
        for s, v in enumerate(vals):
            arr[0, :, s] = v
        return XP.asarray(arr)

    def colb(vals):
        arr = np.zeros((1, n, 3), bool)
        for s, v in enumerate(vals):
            arr[0, :, s] = v
        return XP.asarray(arr)

    tables = {
        "spell_ap": col([3.0, 3.0, 3.0]),
        "spell_rmin": col([1.0, 1.0, 1.0]),
        "spell_rmax": col([6.0, 6.0, 6.0]),
        "spell_damage": col([10.0, 0.0, 0.0]),
        "spell_heal": col([0.0, 0.0, 15.0]),
        "spell_element": col([0, 0, 0]).astype("int32"),
        "spell_ally": colb([False, True, True]),
    }
    if invis_table:
        tables["spell_invis_duration"] = col([0.0, dur, 0.0])
    return cfg, spec, tables


def acts4(pairs):
    """Team-step actions from per-slot (spell, target); move = hold."""
    return {"move": XP.asarray([[1, 1, 1, 1]], dtype="int32"),
            "spell": XP.asarray([[p[0] for p in pairs]], dtype="int32"),
            "target": XP.asarray([[p[1] for p in pairs]], dtype="int32")}


def set_invis(state, slot, rounds):
    """Hand-carry an invisibility pool entry (the shield-test pattern)."""
    out = dict(state)
    r = np.array(state["invis_rounds"], copy=True)
    r[0, slot] = rounds
    out["invis_rounds"] = XP.asarray(r)
    lvl = np.array(state["invis_level"], copy=True)
    lvl[0, slot] = 1.0 if rounds != 0 else 0.0
    out["invis_level"] = XP.asarray(lvl)
    return out


class InvisArmMaskTests(unittest.TestCase):
    """Arm via a 150 spell; masks + step fizzle; ally rows untouched."""

    def test_column_arm_gates_enemy_spells_but_not_ally_rows(self):
        cfg, spec, tables = pairwise(dur=2.0)
        st = initial_state(spec, tables, cfg)
        self.assertIn("invis_rounds", st)
        self.assertEqual([0.0] * 4, V(st, "invis_rounds")[0].tolist())
        # Enemy turn: both enemies cast invisibility on themselves.
        st = step(st, acts4([(PASS3, 0), (PASS3, 1), (1, 2), (1, 3)]),
                  tables, cfg)
        # Holder-acted tick spends one round at the close of the arming
        # turn (erosion-pool anchor): duration 2 reads 1, level 1.
        self.assertEqual([0.0, 0.0, 1.0, 1.0], V(st, "invis_rounds")[0].tolist())
        self.assertEqual([0.0, 0.0, 1.0, 1.0], V(st, "invis_level")[0].tolist())
        masks = action_masks(st, tables, cfg)
        tgt = V(masks, "target")[0]
        self.assertFalse(bool(tgt[0, 0, 2]), "damage offered on invisible enemy 2")
        self.assertFalse(bool(tgt[0, 0, 3]), "damage offered on invisible enemy 3")
        self.assertTrue(bool(tgt[0, 2, 1]), "heal on visible teammate must stay")
        self.assertFalse(bool(masks["spell"][0, 0, 0]),
                         "damage spell still offered with no legal target")
        # Step parity: the same illegal cast fizzles in `step` (no HP
        # moves), while the visible-target control cast lands.
        st = step(st, acts4([(0, 2), (PASS3, 1), (PASS3, 2), (PASS3, 3)]),
                  tables, cfg)
        self.assertEqual(200.0, float(V(st, "hp")[0, 2]))
        # Enemy turn now: ally heal/buff on the invisible teammate 3 is
        # legal in masks and lands (heal would cap at full, so read the
        # mask + a wounded control below instead via slot 3 damage).
        masks = action_masks(st, tables, cfg)
        tgt = V(masks, "target")[0]
        self.assertTrue(bool(tgt[2, 2, 3]),
                        "invisible teammate not healable by its own team")
        self.assertTrue(bool(tgt[2, 0, 0]), "visible foe must stay targetable")
        self.assertEqual([0.0, 0.0, 1.0, 1.0],
                         V(st, "invis_rounds")[0].tolist(),
                         "player turn must not tick the enemy pool")

    def test_zero_duration_column_arms_nothing(self):
        cfg, spec, tables = pairwise(dur=0.0)
        st = initial_state(spec, tables, cfg)
        st = step(st, acts4([(PASS3, 0), (PASS3, 1), (1, 2), (1, 3)]),
                  tables, cfg)
        self.assertEqual([0.0] * 4, V(st, "invis_rounds")[0].tolist())
        self.assertEqual([0.0] * 4, V(st, "invis_level")[0].tolist())

    def test_state_add_150_route_arms_with_duration_fallback(self):
        # No invisibility column: a 150 on the state_add bookkeeping
        # slot arms the pool (the slot itself stays write-only and, on
        # this ally cast, untouched). spell_state_duration reads 0, so
        # the row's spell_duration=3 is the arm duration; the acted
        # tick at the close of the arming turn leaves 2.
        cfg, spec, tables = pairwise(invis_table=False)

        def col(vals):
            arr = np.zeros((1, 4, 3), np.float32)
            for s, v in enumerate(vals):
                arr[0, :, s] = v
            return XP.asarray(arr)

        tables["spell_state_add"] = col([0.0, 150.0, 0.0])
        tables["spell_state_duration"] = col([0.0, 0.0, 0.0])
        tables["spell_duration"] = col([0.0, 3.0, 0.0])
        st = initial_state(spec, tables, cfg)
        self.assertIn("invis_rounds", st,
                      "effect-150 row must allocate the pool at build")
        st = step(st, acts4([(PASS3, 0), (PASS3, 1), (1, 2), (PASS3, 3)]),
                  tables, cfg)
        self.assertEqual(2.0, float(V(st, "invis_rounds")[0, 2]))
        self.assertEqual(1.0, float(V(st, "invis_level")[0, 2]))
        self.assertEqual(0.0, float(V(st, "invis_rounds")[0, 3]))
        self.assertEqual(0.0, float(V(st, "state_id")[0, 2]),
                         "ally-cased 150 must not land on the state slot")

    def test_expiry_at_holder_boundaries_reopens_targeting(self):
        cfg, spec, tables = pairwise(dur=2.0)
        st = initial_state(spec, tables, cfg)
        st = step(st, acts4([(PASS3, 0), (PASS3, 1), (1, 2), (PASS3, 3)]),
                  tables, cfg)
        self.assertEqual(1.0, float(V(st, "invis_rounds")[0, 2]))
        # Player turn passes: the enemy pool does not tick.
        st = step(st, acts4([(PASS3, 0), (PASS3, 1), (PASS3, 2), (PASS3, 3)]),
                  tables, cfg)
        self.assertEqual(1.0, float(V(st, "invis_rounds")[0, 2]))
        # Enemy turn passes: its acted boundary spends the last round.
        st = step(st, acts4([(PASS3, 0), (PASS3, 1), (PASS3, 2), (PASS3, 3)]),
                  tables, cfg)
        self.assertEqual(0.0, float(V(st, "invis_rounds")[0, 2]))
        self.assertEqual(0.0, float(V(st, "invis_level")[0, 2]))
        masks = action_masks(st, tables, cfg)
        self.assertTrue(bool(V(masks, "target")[0, 0, 0, 2]),
                        "expired invisibility must reopen targeting")

    def test_permanent_minus_one_never_expires_and_still_gates(self):
        cfg, spec, tables = pairwise(dur=-1.0)
        st = initial_state(spec, tables, cfg)
        st = step(st, acts4([(PASS3, 0), (PASS3, 1), (1, 2), (PASS3, 3)]),
                  tables, cfg)
        for _ in range(6):
            st = step(st, acts4([(PASS3, 0), (PASS3, 1), (PASS3, 2), (PASS3, 3)]),
                      tables, cfg)
            self.assertEqual(-1.0, float(V(st, "invis_rounds")[0, 2]))
            self.assertEqual(1.0, float(V(st, "invis_level")[0, 2]))
        masks = action_masks(st, tables, cfg)
        self.assertFalse(bool(V(masks, "target")[0, 0, 0, 2]),
                         "permanent invisibility must keep gating")

    def test_death_clears_invisibility(self):
        # The invisibility spell also carries a lethal self-hit (1017):
        # the caster arms on itself and dies in the same cast; the
        # boundary death-clear must leave no pool behind.
        cfg, spec, tables = pairwise(dur=5.0)
        arr = np.zeros((1, 4, 3), np.float32)
        arr[0, :, 1] = 999.0
        tables["spell_self_damage"] = XP.asarray(arr)
        st = initial_state(spec, tables, cfg)
        st = step(st, acts4([(PASS3, 0), (PASS3, 1), (1, 2), (PASS3, 3)]),
                  tables, cfg)
        self.assertFalse(bool(V(st, "alive")[0, 2]))
        self.assertEqual(0.0, float(V(st, "invis_rounds")[0, 2]))
        self.assertEqual(0.0, float(V(st, "invis_level")[0, 2]))


def drive_seq(state, tables, cfg, intent, stop_slot, stop_team, max_steps=80):
    """Micro-step driver: the current actor repeats its scripted
    (spell, target) while AP affords it, else passes; stop when the
    turn returns to (stop_team, turn_pos=stop_slot)."""
    n = cfg.n_actors
    spent = 0
    left = False
    while spent < max_steps:
        slot = int(V(state, "turn_pos")[0])
        team = int(V(state, "acting_team")[0])
        if not (slot == stop_slot and team == stop_team):
            left = True
        if left and slot == stop_slot and team == stop_team:
            break
        spell, tgt = intent.get(slot, (cfg.spells, 0))
        if spell < cfg.spells:
            cost = float(np.asarray(tables["spell_ap"])[0, slot, spell])
            if float(V(state, "ap")[0, slot]) < cost:
                spell = cfg.spells
        sp = np.full((1, n), cfg.spells, dtype=np.int32)
        ta = np.zeros((1, n), dtype=np.int32)
        sp[0, slot] = spell
        ta[0, slot] = tgt
        state = step(state,
                     {"move": XP.asarray([[1] * n], dtype="int32"),
                      "spell": XP.asarray(sp), "target": XP.asarray(ta)},
                     tables, cfg)
        spent += 1
    return state


class InvisTwinParityTests(unittest.TestCase):
    """Same scripted round through both twins: bit-equal snapshots at
    the team boundary (hp, pool, level, alive)."""

    def test_team_seq_parity_round(self):
        intent_team = [
            [(PASS3, 0), (PASS3, 1), (1, 2), (0, 0)],   # enemy: 2 arms, 3 hits 0
            [(0, 3), (PASS3, 1), (PASS3, 2), (PASS3, 3)],  # player: 0 hits 3
        ]
        cfg, spec, tables = pairwise(dur=5.0)
        st_team = initial_state(spec, tables, cfg)
        for pairs in intent_team:
            st_team = step(st_team, acts4(pairs), tables, cfg)

        scfg = replace(cfg, sequential_casts=True)
        st_seq = initial_state(spec, tables, scfg)
        intent = {0: (0, 3), 1: (PASS3, 1), 2: (1, 2), 3: (0, 0)}
        st_seq = drive_seq(st_seq, tables, scfg, intent, stop_slot=2, stop_team=1)
        for key in ("hp", "invis_rounds", "invis_level", "alive"):
            np.testing.assert_array_equal(
                V(st_team, key), V(st_seq, key),
                err_msg="twin divergence on %s" % key)
        # And the semantics both twins agree on: slot 2 armed (5 - 1
        # acted tick = 4), slot 3 took 4x10 from slot 0, slot 0 took
        # 4x10 from slot 3.
        self.assertEqual(4.0, float(V(st_team, "invis_rounds")[0, 2]))
        self.assertEqual(160.0, float(V(st_team, "hp")[0, 0]))
        self.assertEqual(160.0, float(V(st_team, "hp")[0, 3]))

    def test_seq_step_fizzles_on_invisible_enemy(self):
        cfg, spec, tables = pairwise(dur=5.0, seq=True)
        st = initial_state(spec, tables, cfg)
        st = drive_seq(st, tables, cfg,
                       {2: (1, 2), 3: (PASS3, 3)}, stop_slot=0, stop_team=0)
        # The flip closing the enemy turn spent one holder round.
        self.assertEqual(4.0, float(V(st, "invis_rounds")[0, 2]))
        masks = action_masks(st, tables, cfg)
        self.assertFalse(bool(V(masks, "target")[0, 0, 0, 2]))
        st = drive_seq(st, tables, cfg,
                       {0: (0, 2), 1: (PASS3, 1)}, stop_slot=2, stop_team=1)
        self.assertEqual(200.0, float(V(st, "hp")[0, 2]),
                         "seq cast landed on an invisible enemy")


# ------------------------------------------------------------------- grid

def corridor_arena(mid, parking=()):
    from combat.encounter import grid_arenas as ga
    base = 210
    flags = np.zeros(ga.NB_CELLS, dtype=np.int32)
    for dx in range(9):
        flags[ga.POINT_OF[(ga.cell_point(base)[0] + dx,
                           ga.cell_point(base)[1])]] = 3
    for pt in parking:
        flags[ga.POINT_OF[pt]] = 3
    arena = ga.build_arena(mid, flags=flags, with_los=True)
    ga._CACHE[(arena.map_id, True)] = arena
    ga._CACHE[(arena.map_id, False)] = arena
    return arena, base


def pt(base, dx, dy=0):
    from combat.encounter import grid_arenas as ga
    x, y = ga.cell_point(base)
    return ga.POINT_OF[(x + dx, y + dy)]


def grid_spec(cells, aid, apmax, mpmax):
    n = len(cells)
    return {
        "hp": XP.asarray([[200.0] * n]),
        "max_hp": XP.asarray([[200.0] * n]),
        "ap_max": XP.asarray([apmax], dtype=np.float32),
        "mp_max": XP.asarray([mpmax], dtype=np.float32),
        "power": XP.zeros((1, n)),
        "res": XP.zeros((1, n, 5)),
        "dist": XP.asarray([[3.0] * n]),
        "initiative": XP.asarray([[0.0] * n]),
        "alive": XP.asarray([[True] * n]),
        "first_team": XP.asarray([0], dtype="int32"),
        "cell": XP.asarray([cells], dtype=np.int32),
        "arena_id": XP.asarray([aid], dtype=np.int32),
    }


def grid_tables(n, *, dmg=10.0, ap=6.0, rmax=10.0, push=None,
                test_los=False, teleport=None):
    def row(v, dt=np.float32):
        a = np.full((1, n, 2), v, dt)
        a[0, :, 1] = 0
        return XP.asarray(a)

    tables = {
        "spell_ap": row(ap), "spell_rmin": row(1.0),
        "spell_rmax": row(rmax), "spell_damage": row(dmg),
        "spell_heal": row(0.0), "spell_element": row(0, np.int32),
        "spell_ally": row(False, bool),
        "spell_invis_duration": XP.zeros((1, n, 2), dtype=np.float32),
    }
    if test_los:
        tables["spell_test_los"] = XP.asarray(np.stack(
            [np.full((1, n), True), np.zeros((1, n), bool)], axis=-1))
    if push is not None:
        tables["spell_push"] = row(push)
    if teleport is not None:
        kind, ref = teleport
        tables["spell_teleport_kind"] = row(kind)
        tables["spell_teleport_ref"] = row(float(ref))
    return tables


def grid_acts(moves, spells, targets):
    return {"move": XP.asarray([moves], dtype=np.int32),
            "spell": XP.asarray([spells], dtype=np.int32),
            "target": XP.asarray([targets], dtype=np.int32)}


class InvisGridMovementTests(unittest.TestCase):
    def _cfg(self, allies, enemies):
        return Config(allies=allies, enemies=enemies, spells=2,
                      max_rounds=8, max_dist=12, casts_per_turn=4)

    def test_enemy_invisible_cell_is_walkable_onto(self):
        _, base = corridor_arena(999910)
        at0, at3 = pt(base, 0), pt(base, 3)
        cfg = self._cfg(1, 1)
        spec = grid_spec([at0, at3], 999910, [6, 6], [6, 3])
        tables = grid_tables(2)
        st = initial_state(spec, tables, cfg)
        # Control: a visible foe blocks; the approach stops adjacent.
        nxt = step(st, grid_acts([0, 1], [2, 2], [0, 0]), tables, cfg)
        self.assertEqual(pt(base, 2), int(V(nxt, "cell")[0, 0]))
        # Invisible foe: no occupation -- the mover lands on its cell.
        st = set_invis(st, 1, 5.0)
        nxt = step(st, grid_acts([0, 1], [2, 2], [0, 0]), tables, cfg)
        self.assertEqual(at3, int(V(nxt, "cell")[0, 0]),
                         "mover did not pass onto the invisible foe's cell")

    def test_teammate_invisible_still_blocks_enemy_does_not(self):
        park = None
        from combat.encounter import grid_arenas as ga
        corner = ga.cell_point(210)
        park = (corner[0], corner[1] + 3)
        _, base = corridor_arena(999911, parking=[park])
        cfg = self._cfg(2, 2)
        # slots: 0 mover, 1 ally, 2 enemy ref at +6, 3 enemy
        spec = grid_spec([pt(base, 0), pt(base, 3), pt(base, 6), pt(base, 0, 3)],
                         999911, [6, 6, 6, 6], [6, 3, 3, 3])
        tables = grid_tables(4)
        st = initial_state(spec, tables, cfg)
        # Invisible ALLY at +3 blocks the corridor: mover stops at +2.
        nxt = step(set_invis(st, 1, 5.0), grid_acts([0, 1, 1, 1], [2, 2, 2, 2],
                                                    [0, 1, 2, 3]), tables, cfg)
        self.assertEqual(pt(base, 2), int(V(nxt, "cell")[0, 0]),
                         "invisible teammate must still block")
        # Invisible ENEMY mid-corridor: an approach-to-cast snap at
        # fixed range 2 around the visible foe at +6 must walk THROUGH
        # the invisible enemy's cell (+3) and land beyond it at +4.
        # (A pass-approach would instead pick the invisible foe as the
        # nearest-foe reference, so the snap is the clean probe.)
        spec2 = grid_spec([pt(base, 0), pt(base, 0, 3), pt(base, 6), pt(base, 3)],
                          999911, [6, 6, 6, 6], [6, 3, 3, 3])
        tables2 = grid_tables(4, rmax=2.0)
        tables2["spell_rmin"] = XP.asarray(
            np.stack([np.full((1, 4), 2.0), np.zeros((1, 4))], axis=-1),
            dtype=np.float32)
        st2 = initial_state(spec2, tables2, cfg)
        nxt = step(st2, grid_acts([0, 1, 1, 1], [0, 2, 2, 2], [2, 1, 2, 3]),
                   tables2, cfg)
        self.assertEqual(pt(base, 2), int(V(nxt, "cell")[0, 0]),
                         "visible mid-corridor foe must deny the snap cell")
        nxt = step(set_invis(st2, 3, 5.0),
                   grid_acts([0, 1, 1, 1], [0, 2, 2, 2], [2, 1, 2, 3]),
                   tables2, cfg)
        self.assertEqual(pt(base, 4), int(V(nxt, "cell")[0, 0]),
                         "mover did not walk through the invisible enemy")


class InvisGridSlideLosTests(unittest.TestCase):
    def _cfg(self, allies, enemies):
        return Config(allies=allies, enemies=enemies, spells=2,
                      max_rounds=8, max_dist=12, casts_per_turn=4)

    def test_slide_passes_through_invisible_enemy_without_collision(self):
        _, base = corridor_arena(999912)
        cfg = self._cfg(1, 2)
        # caster 0 at +0, victim 1 at +1, blocker 2 at +3; push 4.
        spec = grid_spec([pt(base, 0), pt(base, 1), pt(base, 3)],
                         999912, [6, 6, 6], [3, 3, 3])
        tables = grid_tables(3, dmg=0.0, push=4.0)
        st = initial_state(spec, tables, cfg)
        nxt = step(st, grid_acts([1, 1, 1], [0, 2, 2], [1, 0, 2]), tables, cfg)
        self.assertEqual(pt(base, 2), int(V(nxt, "cell")[0, 1]))
        self.assertEqual(150.0, float(V(nxt, "hp")[0, 1]),
                         "visible blocker must pay slide collision")
        nxt = step(set_invis(st, 2, 5.0),
                   grid_acts([1, 1, 1], [0, 2, 2], [1, 0, 2]), tables, cfg)
        self.assertEqual(pt(base, 5), int(V(nxt, "cell")[0, 1]),
                         "slide stopped at the invisible enemy")
        self.assertEqual(200.0, float(V(nxt, "hp")[0, 1]),
                         "invisible enemy must not collide the slide")

    def test_los_through_invisible_enemy_open_teammate_closed(self):
        _, base = corridor_arena(999913)
        # Enemy blocker invisible to caster: the LoS cast connects.
        cfg = self._cfg(1, 2)
        spec = grid_spec([pt(base, 0), pt(base, 2), pt(base, 4)],
                         999913, [6, 6, 6], [3, 3, 3])
        tables = grid_tables(3, test_los=True)
        st = initial_state(spec, tables, cfg)
        nxt = step(st, grid_acts([1, 1, 1], [0, 2, 2], [2, 1, 2]), tables, cfg)
        self.assertEqual(200.0, float(V(nxt, "hp")[0, 2]),
                         "visible blocker must close dynamic LoS")
        nxt = step(set_invis(st, 1, 5.0),
                   grid_acts([1, 1, 1], [0, 2, 2], [2, 1, 2]), tables, cfg)
        self.assertEqual(190.0, float(V(nxt, "hp")[0, 2]),
                         "cast did not connect through invisible enemy")
        # Invisible TEAMMATE blocker: LoS stays closed.
        cfg2 = self._cfg(2, 1)
        spec2 = grid_spec([pt(base, 0), pt(base, 2), pt(base, 4)],
                          999913, [6, 6, 6], [3, 3, 3])
        st2 = initial_state(spec2, tables, cfg2)
        nxt = step(set_invis(st2, 1, 5.0),
                   grid_acts([1, 1, 1], [0, 2, 2], [2, 1, 2]), tables, cfg2)
        self.assertEqual(200.0, float(V(nxt, "hp")[0, 2]),
                         "invisible teammate must still block LoS")

    def test_teleport_lands_on_invisible_occupant_cell(self):
        _, base = corridor_arena(999914)
        cfg = self._cfg(1, 2)
        dest = pt(base, 5)
        spec = grid_spec([pt(base, 0), pt(base, 1), dest],
                         999914, [6, 6, 6], [3, 3, 3])
        tables = grid_tables(3, dmg=0.0, teleport=(6, dest))
        st = initial_state(spec, tables, cfg)
        nxt = step(st, grid_acts([1, 1, 1], [0, 2, 2], [1, 0, 2]), tables, cfg)
        self.assertEqual(pt(base, 0), int(V(nxt, "cell")[0, 0]),
                         "visible occupant must refuse the landing")
        nxt = step(set_invis(st, 2, 5.0),
                   grid_acts([1, 1, 1], [0, 2, 2], [1, 0, 2]), tables, cfg)
        self.assertEqual(dest, int(V(nxt, "cell")[0, 0]),
                         "teleport refused the invisible occupant's cell")

    def test_grid_occupant_helper_drops_invisible_to_viewer(self):
        from combat.encounter.env import _grid_occupant
        cell = XP.asarray([[10, 20, 20]], dtype="int32")
        alive = XP.asarray([[True, True, True]])
        carried = XP.full((1, 3), -1, dtype="int32")
        dest = XP.asarray([20], dtype="int32")
        occ, found = _grid_occupant(cell, alive, carried, dest)
        self.assertTrue(bool(V({"f": found}, "f")[0]))
        self.assertEqual(1, int(np.asarray(occ)[0]))
        inv = XP.asarray([[False, True, False]])
        occ, found = _grid_occupant(cell, alive, carried, dest, invis_to=inv)
        self.assertTrue(bool(np.asarray(found)[0]))
        self.assertEqual(2, int(np.asarray(occ)[0]),
                         "occupant read must skip the invisible-to-viewer actor")


# ------------------------------------------------------- legacy + heuristic

class InvisLegacyTests(unittest.TestCase):
    def test_no_invis_pack_bit_identical_and_keyless(self):
        from combat.encounter.env import observe
        cfg, spec, tables = pairwise(invis_table=False)
        st = initial_state(spec, tables, cfg)
        self.assertNotIn("invis_rounds", st)
        self.assertNotIn("invis_level", st)
        # Same pack + an all-zero invisibility column: identical fight
        # on every shared key (the pool exists but never arms).
        tables_z = dict(tables)
        tables_z["spell_invis_duration"] = XP.zeros((1, 4, 3), dtype=np.float32)
        stz = initial_state(spec, tables_z, cfg)
        self.assertIn("invis_rounds", stz)
        script = [
            acts4([(0, 3), (PASS3, 1), (0, 0), (PASS3, 3)]),
            acts4([(PASS3, 0), (PASS3, 1), (PASS3, 2), (PASS3, 3)]),
            acts4([(0, 2), (PASS3, 1), (PASS3, 2), (0, 1)]),
        ]
        for a in script:
            st = step(st, a, tables, cfg)
            stz = step(stz, a, tables_z, cfg)
            for key in st:
                np.testing.assert_array_equal(
                    V(st, key), V(stz, key),
                    err_msg="legacy board diverged on %s" % key)
            self.assertEqual([0.0] * 4, V(stz, "invis_rounds")[0].tolist())
            o1, o2 = observe(st, tables, cfg), observe(stz, tables_z, cfg)
            if isinstance(o1, (tuple, list)):
                self.assertEqual(len(o1), len(o2))
                parts = zip(o1, o2)
            else:
                parts = [(o1, o2)]
            for a, b in parts:
                np.testing.assert_array_equal(
                    np.asarray(a), np.asarray(b),
                    err_msg="observation width/content moved")


@unittest.skipUnless(find_spec("jax"), "heuristic requires the backend")
class InvisHeuristicTests(unittest.TestCase):
    def test_heuristic_never_targets_invisible_enemy(self):
        from combat.encounter.heuristic import heuristic_actions
        cfg, spec, tables = pairwise(invis_table=True, first_team=0)
        tables["spell_damage"] = np.asarray(
            np.stack([np.full((1, 4), 10.0), np.zeros((1, 4)),
                      np.zeros((1, 4))], axis=-1), dtype=np.float32)
        st = initial_state(spec, tables, cfg)
        st = set_invis(st, 2, 5.0)   # enemy slot 2 invisible; slot 3 visible
        masks = action_masks(st, tables, cfg)
        self.assertFalse(bool(V(masks, "target")[0, 0, 0, 2]))
        self.assertTrue(bool(V(masks, "target")[0, 0, 0, 3]))
        acts = heuristic_actions(st, tables, cfg)
        spell = int(V(acts, "spell")[0, 0])
        target = int(V(acts, "target")[0, 0])
        if spell == 0:
            self.assertNotEqual(2, target,
                                "heuristic picked the invisible enemy")
        self.assertTrue(bool(V(masks, "target")[0, 0, spell, target]),
                        "heuristic action outside the mask")


if __name__ == "__main__":
    unittest.main()
