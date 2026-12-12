"""w35/w36 physics emission in generated packs (`tools/generate_encounters.py`).

The generator registered none of the physics columns, so `--mech-tables`
packs silently zeroed timer/dispel/clamp/immunity/cooldown/steal/self-damage
physics even though the adapter prices them under the same flag.

Two layers, kept separate on purpose:

* Registration/assembly (this change's write-set): pinned here with stub
  adapter output -- contract names verbatim, shapes, env-mirrored defaults
  (`spell_cooldown_set` -1.0, rest 0.0), priced passthrough, and the
  scalar-index -> per-element-vector expansion for `spell_self_damage_elem`.
  No `adapter.build` pricing call is involved.
* Full pack generation through the real adapter: runs only when the known
  base-main blocker is absent (see `_adapter_pricing_broken`); on the broken
  base it skips with that reason instead of failing on code owned by the
  live_adapter worker.
"""

from __future__ import annotations

import importlib.util
import inspect
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DN = Path(__file__).resolve().parent.parent
GG = DN / "data" / "game_graph"
GENERATOR = DN / "tools" / "generate_encounters.py"

from combat.encounter.env import Config  # noqa: E402
from combat.encounter import live_adapter  # noqa: E402

# Contract, verbatim (w35/w36): do not rename.
CONTRACT = (
    "spell_duration_cut", "spell_dispel_spell", "spell_dispel_all",
    "spell_roll_clamp", "spell_roll_clamp_duration",
    "spell_steal_damage", "spell_steal_element",
    "spell_immunity_spell", "spell_immunity_duration",
    "spell_cooldown_mod_spell", "spell_cooldown_mod", "spell_cooldown_set",
    "spell_self_damage", "spell_self_damage_elem", "spell_self_heal",
)

# Pre-fix legacy key set (no --mech-tables), same pin as
# test_generate_encounters.LEGACY_KEYS.
LEGACY_KEYS = frozenset({
    "_classes", "alive", "ap_max", "boss", "boss_pack", "dist", "first_team",
    "group", "hp", "initiative", "level", "max_hp", "monster_id", "mp_max",
    "player_hp_per_level", "player_stats_source", "power", "res",
    "spell_ally", "spell_ap", "spell_damage", "spell_dmg_max",
    "spell_dmg_min", "spell_element", "spell_heal", "spell_ids",
    "spell_rmax", "spell_rmin"})


def _load_generator():
    spec = importlib.util.spec_from_file_location("w40_generate_encounters",
                                                  GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PhysicsContractUnitTests(unittest.TestCase):
    """Registration + row-source assembly against stub tables (no pricing)."""

    @classmethod
    def setUpClass(cls):
        cls.gen = _load_generator()
        cls.cfg = SimpleNamespace(n_actors=3, spells=2)

    def test_contract_names_verbatim_and_defaults(self):
        self.assertEqual(CONTRACT, tuple(self.gen.PHYSICS_COLUMNS))
        self.assertEqual({c: (-1.0 if c == "spell_cooldown_set" else 0.0)
                          for c in CONTRACT},
                         dict(self.gen.PHYSICS_DEFAULTS))

    def test_fallback_defaults_when_no_source_carries_the_key(self):
        for col in CONTRACT:
            out = self.gen._pack_row_source(col, {}, {}, self.cfg)
            want = ((-1.0 if col == "spell_cooldown_set" else 0.0))
            want_shape = (3, 2, 5) if col == "spell_self_damage_elem" else (3, 2)
            self.assertEqual(want_shape, out.shape, col)
            np.testing.assert_array_equal(
                out, np.full(want_shape, want, dtype=np.float32), col)

    def test_priced_scalar_passthrough(self):
        tables = {"spell_duration_cut": np.array(
            [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=np.float32)}
        out = self.gen._pack_row_source("spell_duration_cut", {}, tables,
                                        self.cfg)
        np.testing.assert_array_equal(out, tables["spell_duration_cut"][0])

    def test_self_damage_elem_scalar_index_expands_priced(self):
        # live_adapter prices spell_self_damage_elem as a scalar dominant
        # element index; the pack contract is [N, S, 5] amounts summing to
        # spell_self_damage.
        tables = {
            "spell_self_damage": np.array(
                [[[0.0, 30.0], [0.0, 0.0], [7.0, 0.0]]], dtype=np.float32),
            "spell_self_damage_elem": np.array(
                [[[0, 2], [0, 0], [4, 0]]], dtype=np.float32)}
        out = self.gen._pack_row_source("spell_self_damage_elem", {}, tables,
                                        self.cfg)
        self.assertEqual((3, 2, 5), out.shape)
        np.testing.assert_array_equal(out[0, 1], [0, 0, 30.0, 0, 0])
        np.testing.assert_array_equal(out[2, 0], [0, 0, 0, 0, 7.0])
        np.testing.assert_allclose(out.sum(axis=-1),
                                   tables["spell_self_damage"][0])

    def test_self_damage_elem_vector_passthrough_and_no_amount_zero(self):
        vec = np.zeros((1, 3, 2, 5), dtype=np.float32)
        vec[0, 0, 0, 1] = 9.0
        out = self.gen._pack_row_source(
            "spell_self_damage_elem", {}, {"spell_self_damage_elem": vec},
            self.cfg)
        np.testing.assert_array_equal(out, vec[0])
        # Index-priced but no amount source: shape correct, amounts zero.
        idx = np.zeros((1, 3, 2), dtype=np.float32)
        out = self.gen._pack_row_source(
            "spell_self_damage_elem", {}, {"spell_self_damage_elem": idx},
            self.cfg)
        self.assertEqual((3, 2, 5), out.shape)
        np.testing.assert_array_equal(out, np.zeros((3, 2, 5), dtype=np.float32))


class _StubAdapter:
    """FightAdapter stand-in: real cfg/monsters, synthetic tables.

    Mirrors the adapter's gating: physics/mech tables exist only when
    `mech_tables=True`. Priced cells are planted at known coordinates;
    `spell_immunity_*` / `spell_self_heal` are omitted from the tables so
    the generator's fallback defaults carry them.
    """

    monsters = None

    def __init__(self, cfg, mech_tables=False):
        self.cfg = cfg
        self.mech_tables = bool(mech_tables)
        self.monsters = type(self).monsters

    def player_kit_pins(self, kit_rows):
        # The generator calls this on the adapter (kitpins wave); the
        # stub pins nothing (pre-existing stub gap -- its absence errored
        # StubPackEmissionTests setup before w49-killgate touched it).
        return []

    def build(self, fighters, player_spells, pins=None, map_id=None):
        cfg, N, S = self.cfg, self.cfg.n_actors, self.cfg.spells
        z = lambda: np.zeros((1, N, S), dtype=np.float32)  # noqa: E731
        tables = {k: z() for k in (
            "spell_ap", "spell_damage", "spell_heal", "spell_rmin",
            "spell_rmax", "spell_dmg_min", "spell_dmg_max")}
        tables["spell_element"] = np.zeros((1, N, S), dtype=np.int32)
        tables["spell_ally"] = np.zeros((1, N, S), dtype=bool)
        tables["spell_ids"] = np.full((1, N, S), -1, dtype=np.int32)
        if self.mech_tables:
            for k in ("spell_kill", "spell_push", "spell_ap_delta",
                      "spell_mp_delta", "spell_duration",
                      "spell_triggered_start_of_turn",
                      "spell_triggered_end_of_turn", "spell_state_add",
                      "spell_state_remove", "spell_state_duration",
                      "spell_summon_bodies", "spell_summon_hp",
                      "spell_summon_damage", "spell_shield",
                      "spell_max_cast_turn", "spell_max_cast_target",
                      "spell_max_cast_fight", "spell_initial_cooldown",
                      "spell_global_cooldown", "spell_min_cast_interval",
                      "spell_triggered_start_of_turn_heal",
                      "spell_triggered_end_of_turn_heal"):
                tables[k] = z()
            for k in ("spell_damage_elem", "spell_triggered_start_of_turn_elem",
                      "spell_triggered_end_of_turn_elem"):
                tables[k] = np.zeros((1, N, S, 5), dtype=np.float32)
            omit = {"spell_immunity_spell", "spell_immunity_duration",
                    "spell_self_heal"}
            for k in CONTRACT:
                if k not in omit:
                    tables[k] = z()
            tables["spell_duration_cut"][0, 0, 0] = 2.0
            tables["spell_cooldown_set"][:] = -1.0
            tables["spell_cooldown_set"][0, 1, 0] = 3.0
            tables["spell_self_damage"][0, 0, 1] = 30.0
            tables["spell_self_damage_elem"][0, 0, 1] = 2.0
        spec = {
            "hp": np.full((1, N), 100.0, dtype=np.float32),
            "max_hp": np.full((1, N), 100.0, dtype=np.float32),
            "ap_max": np.full((1, N), 6.0, dtype=np.float32),
            "mp_max": np.full((1, N), 3.0, dtype=np.float32),
            "power": np.zeros((1, N), dtype=np.float32),
            "res": np.zeros((1, N, 5), dtype=np.float32),
            "dist": np.zeros((1, N, N), dtype=np.float32),
            "initiative": np.tile(np.arange(N, dtype=np.float32), (1, 1)),
            "alive": np.ones((1, N), dtype=bool),
        }
        return spec, tables, {}, []


def _run_stub_pack(gen, out: Path, mech: bool, samples: int = 4) -> dict:
    real_adapter, real_argv = gen.FightAdapter, sys.argv
    gen.FightAdapter = _StubAdapter
    try:
        sys.argv = ["generate_encounters.py", "--samples", str(samples),
                    "--seed", "11", "--class-name", "Sram", "--out", str(out)]
        if mech:
            sys.argv.append("--mech-tables")
        assert gen.main() == 0
    finally:
        gen.FightAdapter, sys.argv = real_adapter, real_argv
    with np.load(out) as data:
        return {k: data[k] for k in data.files}


class StubPackEmissionTests(unittest.TestCase):
    """Generated-pack emission with stub adapter output (no adapter.build)."""

    @classmethod
    def setUpClass(cls):
        if not (GG / "spawn_pools.jsonl").is_file() \
                or not GG.joinpath("live_fights").is_dir():
            raise unittest.SkipTest("game-graph data not present")
        cls.gen = _load_generator()
        _StubAdapter.monsters = live_adapter.FightAdapter(Config()).monsters
        cls.tmp = tempfile.TemporaryDirectory(prefix="w40_gen_")
        tmp = Path(cls.tmp.name)
        cls.mech = _run_stub_pack(cls.gen, tmp / "mech.npz", mech=True)
        cls.legacy = _run_stub_pack(cls.gen, tmp / "legacy.npz", mech=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _shapes(self):
        cfg = Config()
        B = self.mech["hp"].shape[0]
        return {c: ((B, cfg.n_actors, cfg.spells, 5)
                    if c == "spell_self_damage_elem"
                    else (B, cfg.n_actors, cfg.spells)) for c in CONTRACT}

    def test_every_contract_column_present_with_correct_shape(self):
        for col, want in self._shapes().items():
            self.assertIn(col, self.mech, col)
            self.assertEqual(want, self.mech[col].shape, col)
            self.assertTrue(np.all(np.isfinite(self.mech[col])), col)

    def test_priced_values_and_fallback_defaults_reach_the_pack(self):
        pack = self.mech
        np.testing.assert_array_equal(pack["spell_duration_cut"][:, 0, 0], 2.0)
        # Priced -1 sentinel everywhere except the planted set value.
        cd = pack["spell_cooldown_set"]
        self.assertTrue(bool((cd[:, 1, 0] == 3.0).all()))
        self.assertTrue(bool((cd[:, 0, 0] == -1.0).all()))
        # Omitted from stub tables -> generator fallback 0.0.
        for col in ("spell_immunity_spell", "spell_immunity_duration",
                    "spell_self_heal"):
            np.testing.assert_array_equal(
                pack[col], np.zeros(pack[col].shape, dtype=np.float32), col)
        # Self-damage element vector: planted 30.0 at element 2, sums to scalar.
        np.testing.assert_array_equal(
            pack["spell_self_damage_elem"][:, 0, 1],
            np.broadcast_to([0, 0, 30.0, 0, 0],
                            pack["spell_self_damage_elem"][:, 0, 1].shape))
        np.testing.assert_allclose(pack["spell_self_damage_elem"].sum(axis=-1),
                                   pack["spell_self_damage"])

    def test_legacy_pack_key_set_and_shapes_unchanged(self):
        self.assertEqual(LEGACY_KEYS, frozenset(self.legacy))
        for col in CONTRACT:
            self.assertNotIn(col, self.legacy, col)
        cfg = Config()
        B = self.legacy["hp"].shape[0]
        self.assertEqual((B, cfg.n_actors), self.legacy["hp"].shape)
        for col in ("spell_ap", "spell_damage", "spell_heal", "spell_ids",
                    "spell_element"):
            self.assertEqual((B, cfg.n_actors, cfg.spells),
                             self.legacy[col].shape, col)


def _adapter_pricing_broken() -> bool:
    """Known base-main blocker in live_adapter (owned by w40-buff-price):
    `expected_damage`/`_apply_triggered_split` bodies use a `level_resolver`
    their defs dropped, and `_triggered_heal` is undefined -- any real
    `adapter.build` pack generation dies before emission is reached."""
    return ("level_resolver" not in inspect.signature(
                live_adapter.expected_damage).parameters
            or "level_resolver" not in inspect.signature(
                live_adapter._apply_triggered_split).parameters
            or not hasattr(live_adapter, "_triggered_heal"))


class FullPackGenerationTests(unittest.TestCase):
    """Real pack generation, once the adapter-pricing blocker lands."""

    def test_mech_pack_carries_contract_and_legacy_unchanged(self):
        if _adapter_pricing_broken():
            raise unittest.SkipTest(
                "base-main live_adapter blocker (expected_damage lacks "
                "level_resolver; owned by w40-buff-price) -- registration "
                "is pinned by the stub/unit tests above")
        if not (GG / "spawn_pools.jsonl").is_file() \
                or not GG.joinpath("live_fights").is_dir():
            raise unittest.SkipTest("game-graph data not present")
        cfg = Config()
        with tempfile.TemporaryDirectory(prefix="w40_full_") as td:
            tmp = Path(td)
            packs = {}
            for name, mech in (("mech", True), ("legacy", False)):
                out = tmp / f"{name}.npz"
                cmd = [sys.executable, str(GENERATOR), "--samples", "8",
                       "--seed", "11", "--class-name", "Sram",
                       "--out", str(out)]
                if mech:
                    cmd.append("--mech-tables")
                subprocess.run(cmd, cwd=str(DN), check=True,
                               capture_output=True, text=True)
                with np.load(out) as data:
                    packs[name] = {k: data[k] for k in data.files}
        self.assertEqual(LEGACY_KEYS, frozenset(packs["legacy"]))
        for col in CONTRACT:
            self.assertNotIn(col, packs["legacy"], col)
        pack = packs["mech"]
        B = pack["hp"].shape[0]
        self.assertGreater(B, 0)
        for col in CONTRACT:
            self.assertIn(col, pack, col)
            want = ((B, cfg.n_actors, cfg.spells, 5)
                    if col == "spell_self_damage_elem"
                    else (B, cfg.n_actors, cfg.spells))
            self.assertEqual(want, pack[col].shape, col)
            self.assertTrue(np.all(np.isfinite(pack[col])), col)
        # Unset cooldown sentinel on occupied actors (player + real monsters).
        occ = np.zeros(pack["monster_id"].shape, dtype=bool)
        occ[:, 0] = True
        occ |= pack["monster_id"] != 0
        cd = pack["spell_cooldown_set"][occ]
        self.assertTrue(bool((cd >= -1.0).all()))
        self.assertTrue(bool((cd == -1.0).any()))
        self.assertTrue(bool((pack["spell_self_damage_elem"] >= 0).all()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
