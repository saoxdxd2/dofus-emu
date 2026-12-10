# Goal
- "what left that can be done and will totaly change the game like implementing the Geometry and Mechanics still missing physics?" + "continue"
- Finish all missing Dofus Touch combat physics/geometry so policies train to beat every boss/mob on every class; Kaggle GPU/TPU max-stats curriculum after local prep.

Start SHA: f43c92246d350c8b61d52f5f603cc972b6a96e89 (main, clean tree, user-pushed fixes included)

## Assumptions
- env.py:1620 dup-damage break fixed upstream (py_compile clean at HEAD).
- test_generate_encounters.py:416-419 class-body artifact STILL breaks collection at HEAD.
- w34 buff valuation live-dead: heuristic.py:35-53 reads spell_buff_*, zero emitters (grep: mechanics/live_adapter/touch_source have no buff pricing).
- w35/w36 physics columns emitted by live_adapter.py:1889-1924, absent from build_dataset.py + tools/generate_encounters.py -> zero effect in training packs.

## Waves
- w40-test-repair: fix test_generate_encounters.py class-body artifact. Write-set: that file only.
- w40-emit-buildds: register+emit w35/w36 columns in build_dataset.py. Write-set: build_dataset.py + new test_build_dataset_emission40.py.
- w40-emit-gen: register+emit same columns in tools/generate_encounters.py. Write-set: that file + new test_generate_emission40.py.
- w40-buff-price: price+emit spell_buff_* in mechanics.py+live_adapter.py. Write-set: those + new test_buff_emission40.py.
- Next (post-w40): grid wave 2 (destination-cell heads = Wave 0 hot contract; dynamic LoS; teleport/swap/carry; 2873 symmetry), summons wave, zone objects, monster-AI fit, env.py split, replay re-baseline + mech pack regen, Phase-1 pilot.

## Decisions
- Column contract (fixed this wave, verbatim in worker prompts): spell_duration_cut, spell_dispel_spell, spell_dispel_all, spell_roll_clamp, spell_roll_clamp_duration, spell_steal_damage, spell_steal_element, spell_immunity_spell, spell_immunity_duration, spell_cooldown_mod_spell, spell_cooldown_mod, spell_cooldown_set, spell_self_damage, spell_self_damage_elem, spell_self_heal. Sources: env.py:227-238,813-840; live_adapter.py:1889-1924.
- Buff contract (w40-buff-price): spell_buff_ap/mp/power/range [B,N,S], spell_buff_resist [B,N,S,5], spell_buff_active, spell_shield/spell_buff_shield per heuristic.py:35-53,203-349.
- mech_tables=false legacy outputs bit-identical; presence-gated physics only.
- PYTEST BUDGET: workers = ONE targeted invocation on directly-affected files; integrator = one chunked per-file pass; no reruns/xdist.
- No merge/push without paired eval gates. Zero-lock: workers in .worktrees/<id> on agent/<id>, disjoint write-sets.

## Absorbed
- w40-test-repair@2f85b80: artifact fixed, collection NameError gone, repaired test passes. 19 GeneratedPack* errors = pre-existing main bug below.
- w40-emit-buildds@0007735: 15 w35/w36 columns in build_dataset (both loops), legacy build(8,5) SHA256 identical, 4/4 new tests pass.
- w40-emit-gen@ba127c4: 15 PHYSICS_COLUMNS under --mech-tables only, legacy 28-key set unchanged, priced passthrough + defaults. 7 passed/1 skipped/1 failed (own assertion shape, values correct, fixed unrun per budget). Real pack-gen unverified (live_adapter blocker).
- w40-buff-price@15c092b: mechanics.buff_columns_for_effects (AP 111/120, MP 128/78, range 117/136, %power char17/138, %resist 210-214+1076, shield via shield_points) wired mechanic_columns/encode_level/columns_from_record; live_adapter emits spell_buff_*+spell_buff_active(zeros) under mech_tables only; 15 passed. Resolver mismatches fixed x5 (expected_damage, expected_damage_by_elem threading, _triggered_damage shadow, missing _triggered_heal renamed+defined, _apply_triggered_split param). Flags: duplicate _triggered_damage defs remain; _partition_damage falls through to None (pricing semantics, untouched).
- INTEGRATE dispatched: w40-integrate merges test-repair->emit-buildds->emit-gen->buff-price onto staging from f43c922, chunked per-file pass, FF main if green. env self_damage_elem unification AFTER (needs merged semantics).
- DIVERGENCE to unify in env follow-up: spell_self_damage_elem encoding — buildds scalar path one-hots the index; gen expands weighted amounts summing to spell_self_damage ([B,N,S,5], damage_elem semantics). env.py:814/1635 gathers scalar index today. Pick amounts-vector semantics (gen) unless reviewer shows buildds rows type real vectors; fix loser.

## Queued needs (post-w40 integrate)
- expected_damage: live_adapter.py:613 def lacks level_resolver param used by body+docstring; call :748 passes 3 args. Fix relayed to w40-buff-price. Check expected_damage_by_elem:589 callers too.
- env.py: spell_self_damage_elem gather is scalar-index shaped on main; 4D [B,N,S,5] consumption needs env-side follow-up (w36 gap).
- Row sources price no self_* yet (touch_source.slot / live pricing follow-up).
- build_dataset: *_elem table keys never registered (tables ~480-492); loops 377-381/689-693 dormant, KeyError on real vector rows. Register or remove.
- Buff columns registration in build_dataset/gen (after w40-buff-price lands pricing in live_adapter).

## Open items
- w40 absorb + integrate; then grid/summons/zones waves; replay re-baseline (tools/sim_parity_batch.py -> /tmp/opencode/); regenerate mech packs (--mech-tables, --grid boss); Phase-1 pilot (49->69 padder) before Kaggle.
