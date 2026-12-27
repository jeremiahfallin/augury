"""Regression tests for deep-audit fixes in search, belief, CTS, tournament, eval, and analysis."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl import auxiliary, evaluate
from ppokemon_rl.agent import AgentConfig, make_agent, save_agent
from ppokemon_rl.analyze_replays import analyze_dir
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.belief import (
    MonBelief,
    SpreadBeliefTracker,
    _TurnSnapshot,
    build_candidate_pool_and_prior,
)
from ppokemon_rl.cts import (
    SingleEnvCTSTracker,
    _normalize_prior_key,
    cts_dex_maps,
    sample_cts_world_sets,
)
from ppokemon_rl.cts_belief import (
    mask_dropped_history,
)
from ppokemon_rl.lying_test import _swap_species_structured
from ppokemon_rl.panel import average
from ppokemon_rl.search import (
    MatrixSearcher,
    SearchConfig,
    _is_mega_forme,
    _is_rest_sleep,
    _matrix_game_values,
    _resample_hidden_counters,
    _state_has_hidden_counters,
    solve_bayesian_nash_rm_plus,
)
from ppokemon_rl.showdown import Mirror
from ppokemon_rl.species_eval import evaluate_species
from ppokemon_rl.structured import MON_KNOWN_COL, StructuredObs
from ppokemon_rl.teams import build_team_pool
from ppokemon_rl.tournament import Participant, TournamentLedger, solve_bradley_terry


def _tiny_transformer(*, cts: bool = False):
    torch.manual_seed(0)
    return make_agent(AgentConfig(
        arch="transformer",
        d_model=32,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        loops=2,
        pair_dim=16,
        aux=auxiliary.parse_heads("all,cts" if cts else "all"),
        cts=cts,
    )).eval()


def test_cts_update_and_mask_permutes_rows_when_len_matches_struct():
    """High #1: VecCTSTracker.update_and_mask must index by `slots` even when len(slots)==len(struct)."""
    rng = random.Random(51)
    pool, _ = build_team_pool("meta", rng)
    env = ppk_py.Env("7,8,9,10", pool.team(0), pool.team(1))
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    cands = np.arange(min(3, len(env.legal_choices(0))))

    payoffs = []
    for spare in (0, 1):
        searcher = MatrixSearcher(
            _tiny_transformer(cts=True), "cpu",
            SearchConfig(threads=2, amp=False, cts=True, sym_value=True),
            rng=random.Random(1),
        )
        trackers = [searcher._get_cts_tracker(env, s) for s in (0, 1)]
        for s in (0, 1):
            trackers[s].observe(env, s)
        payoffs.append(searcher._rollout_world(
            searcher._make_pool(env, len(cands) * len(cands) * 2 + spare),
            env, 0, cands, cands, False, 2,
            me_cts=trackers[0], opp_cts=trackers[1],
        )[0])
    assert np.allclose(payoffs[0], payoffs[1], atol=1e-5)


def test_cts_prior_key_handles_meta_mc_and_meta_md():
    """High #6: _normalize_prior_key preserves meta_mc and meta_md instead of resolving to disk."""
    assert _normalize_prior_key("meta_mc") == "meta_mc"
    assert _normalize_prior_key("META_MD") == "meta_md"
    assert _normalize_prior_key("meta") == "meta"
    assert _normalize_prior_key("none") == "none"


def test_cts_belief_prior_unknown_moves_not_support_and_refresh_preserves_ll():
    """High #3: CTS moves=[] must not assign 0-Atk support spreads as MAP; prior refresh preserves LL."""
    # Base-130 Atk / 102 Spe Garchomp with 0 moves revealed (CTS Turn 0)
    cands, lw = build_candidate_pool_and_prior((108, 130, 95, 80, 85, 102), "", "", [])
    probs = np.exp(lw)
    map_c = cands[int(np.argmax(probs))]
    assert map_c.evs[1] >= 18, f"Expected offensive MAP spread for CTS Garchomp, got {map_c}"

    # Prior refresh when Choice Scarf + moves are revealed preserves accumulated speed likelihoods
    mb = MonBelief(team_index=0, species="Garchomp", candidates=cands, log_weights=lw)
    ll = np.array([0.0 if c.evs[5] >= 28 else math.log(0.02) for c in cands], dtype=np.float64)
    mb.update_log_likelihood(ll, kind="speed")
    new_cands, new_lw = build_candidate_pool_and_prior(
        (108, 130, 95, 80, 85, 102), "Choice Scarf", "Rough Skin", ["earthquake", "dragonclaw"],
    )
    mb.refresh_prior(new_cands, new_lw, ("choicescarf", "roughskin", ("dragonclaw", "earthquake"), False))
    fast_mass = sum(float(mb.probs[i]) for i, c in enumerate(mb.candidates) if c.evs[5] >= 28)
    assert fast_mass > 0.95 and mb.speed_updates == 1


def test_belief_trick_room_expiration_does_not_invert_speed_updates():
    """High #2: Trick Room expiring at end-of-turn must not invert move-order speed beliefs."""
    tr = SpreadBeliefTracker()
    # Foe: base 85 Spe (raw Spe ~94..150); Own: raw Spe 130
    foe_bs = (80, 100, 80, 80, 80, 85)
    cands, lw = build_candidate_pool_and_prior(foe_bs, "", "", ["earthquake", "protect"])
    tr._beliefs[0] = MonBelief(team_index=0, species="TestMon", candidates=cands, log_weights=lw)

    eq_id = ppk_py.dex_lookup("move", "earthquake")
    assert eq_id is not None and eq_id > 0

    own_mon = {
        "teamIndex": 0, "active": True, "fainted": False, "hp": 150, "maxhp": 150,
        "stats": {"atk": 130, "def": 100, "spa": 100, "spd": 100, "spe": 130},
        "boosts": {}, "item": "", "itemGone": True, "ability": "", "status": "",
        "types": ["Normal"], "volatiles": {},
    }
    foe_mon = {
        "teamIndex": 0, "active": True, "fainted": False, "hp_pct": 100,
        "baseStats": foe_bs, "boosts": {}, "item": "", "itemGone": True, "ability": "",
        "status": "", "types": ["Ground"], "volatiles": {}, "species": "TestMon",
    }
    # Under Trick Room (prev.trick_room=True), foe moves BEFORE own (130 Spe) => foe is SLOWER (< 130)!
    # Then Trick Room expires at end-of-turn (_EV_PSEUDO_WEATHER after moves, curr.trick_room=False).
    prev_snap = _TurnSnapshot(
        turn=5, weather="", terrain="", trick_room=True,
        own_tailwind=False, foe_tailwind=False,
        own_reflect=False, own_lightscreen=False, own_auroraveil=False,
        foe_reflect=False, foe_lightscreen=False, foe_auroraveil=False,
        own_mons={0: own_mon}, foe_mons={0: foe_mon}, canon_history=[],
    )
    curr_snap = _TurnSnapshot(
        turn=6, weather="", terrain="", trick_room=False,
        own_tailwind=False, foe_tailwind=False,
        own_reflect=False, own_lightscreen=False, own_auroraveil=False,
        foe_reflect=False, foe_lightscreen=False, foe_auroraveil=False,
        own_mons={0: own_mon}, foe_mons={0: foe_mon},
        canon_history=[
            (1, 1, 0, 0, int(eq_id)),  # foe moved first under Trick Room
            (1, 0, 0, 0, int(eq_id)),  # own moved second under Trick Room
            (7, 2, -1, -1, 1),         # Trick Room expired during end-of-turn residual!
        ],
    )
    tr._process_turn(prev_snap, curr_snap)
    b = tr._beliefs[0]
    assert b.speed_updates == 1
    slow_mass = sum(float(b.probs[i]) for i, c in enumerate(b.candidates) if c.raw_stat(foe_bs, "spe") < 130)
    assert slow_mass > 0.80, f"TR expiration inverted speed belief! slow_mass={slow_mass:.3f}"


def test_belief_sample_spreads_unbiased_for_many_worlds():
    """Medium #8: For W=8 and p_map=0.80, sample_spreads_for_worlds must not cap MAP at 1/W."""
    tr = SpreadBeliefTracker()
    cands, _ = build_candidate_pool_and_prior((108, 130, 95, 80, 85, 102), "Choice Scarf", "Rough Skin", ["earthquake"])
    probs = np.full(len(cands), 0.20 / (len(cands) - 1), dtype=np.float64)
    probs[0] = 0.80
    tr._beliefs[0] = MonBelief(team_index=0, species="Garchomp", candidates=cands, log_weights=np.log(probs))

    map_dict = cands[0].to_dict()
    hits = 0
    trials = 200
    w_cnt = 8
    rng = random.Random(42)
    for _ in range(trials):
        ws = tr.sample_spreads_for_worlds(w_cnt, rng, n_mons=1)
        hits += sum(1 for w in ws if w[0] == map_dict)
    emp_freq = hits / (trials * w_cnt)
    assert 0.75 <= emp_freq <= 0.85, f"Expected MAP freq ~0.80, got {emp_freq:.3f}"


def test_bradley_terry_zero_mean_ci95_without_anchor():
    """High #4: solve_bradley_terry(..., anchor=None) must produce calibrated finite CI95."""
    res2 = solve_bradley_terry(["A", "B"], {("A", "B"): (600.0, 1000.0)}, anchor=None)
    assert 5.0 < res2["A"]["ci95"] < 25.0
    assert 5.0 < res2["B"]["ci95"] < 25.0

    names10 = [f"P{i}" for i in range(10)]
    games10 = {(f"P{i}", f"P{j}"): (500.0, 1000.0) for i in range(10) for j in range(i + 1, 10)}
    res10 = solve_bradley_terry(names10, games10, anchor=None)
    assert 2.0 < res10["P0"]["ci95"] < 20.0


def test_is_mega_forme_distinguishes_non_mega_forme_changes():
    """High #5: Only Mega/Primal formes keep their item in CTS determinization."""
    assert _is_mega_forme({"species": "Charizard-Mega-Y", "baseSpecies": "Charizard"})
    assert _is_mega_forme({"species": "Garchomp-Mega-Z", "baseSpecies": "Garchomp"})
    assert _is_mega_forme({"species": "Groudon-Primal", "baseSpecies": "Groudon"})
    assert not _is_mega_forme({"species": "Mimikyu-Busted", "baseSpecies": "Mimikyu"})
    assert not _is_mega_forme({"species": "Aegislash-Blade", "baseSpecies": "Aegislash"})
    assert not _is_mega_forme({"species": "Palafin-Hero", "baseSpecies": "Palafin"})
    assert not _is_mega_forme({"species": "Terapagos-Terastal", "baseSpecies": "Terapagos"})


def test_item_clause_enforced_for_consumed_items_and_mega_limit():
    """Medium #10: Consumed revealed items still count for VGC Item Clause; <= 1 Mega Stone in fallback."""
    dex = cts_dex_maps("none")
    sash_id = dex.item_to_id["focussash"]
    tr = SingleEnvCTSTracker()
    tr._vec.rev_item[0, 0] = sash_id

    pub_mons = [
        {"species": "Dragonite", "level": 50, "gender": "", "teamIndex": 0, "itemGone": True, "seenOnField": True},
        {"species": "Garchomp", "level": 50, "gender": "", "teamIndex": 1, "itemGone": False, "seenOnField": False},
        {"species": "Charizard", "level": 50, "gender": "", "teamIndex": 2, "itemGone": False, "seenOnField": False},
        {"species": "Lucario", "level": 50, "gender": "", "teamIndex": 3, "itemGone": False, "seenOnField": False},
        {"species": "Gengar", "level": 50, "gender": "", "teamIndex": 4, "itemGone": False, "seenOnField": False},
        {"species": "Gyarados", "level": 50, "gender": "", "teamIndex": 5, "itemGone": False, "seenOnField": False},
    ]
    # Force item_logits to overwhelmingly prefer Focus Sash on mon 1
    it_logits = np.full((6, ppk_py.ITEM_VOCAB), -10.0, dtype=np.float32)
    it_logits[:, sash_id] = 20.0
    row_by_ti = {i: i for i in range(6)}

    sets = sample_cts_world_sets(
        pub_mons, tr, random.Random(7),
        item_logits=it_logits, row_by_ti=row_by_ti, cts_prior="none",
    )
    assert sets[0]["item"] == ""
    assert all(s["item"] != "focussash" for s in sets[1:]), "Focus Sash duplicated despite consumed reveal!"

    # Also verify <= 1 Mega Stone when logits strongly prefer Mega Stones for every species
    mega_logits = np.full((6, ppk_py.ITEM_VOCAB), -10.0, dtype=np.float32)
    for mid in dex.mega_stone_ids:
        if 0 < mid < mega_logits.shape[1]:
            mega_logits[:, mid] = 20.0
    sets_m = sample_cts_world_sets(
        pub_mons, tr, random.Random(8),
        item_logits=mega_logits, row_by_ti=row_by_ti, cts_prior="none",
    )
    n_megas = sum(1 for s in sets_m if dex.item_to_id.get(s["item"], 0) in dex.mega_stone_ids)
    assert n_megas <= 1, f"Expected <= 1 Mega Stone per world, got {n_megas}"


def test_mask_dropped_history_zeroes_dropped_foe_events():
    """Medium #11: mask_dropped_history removes history rows matching dropped reveals."""
    orig = torch.zeros((1, 12, 10), dtype=torch.long)
    orig[0, 6, 1] = 15  # foe 0 item
    orig[0, 6, 2] = 22  # foe 0 ability
    orig[0, 6, 3] = 77  # foe 0 move
    dropped = orig.clone()
    dropped[0, 6, 1] = 0  # drop item
    dropped[0, 6, 3] = 0  # drop move

    hist = torch.zeros((1, 16, 5), dtype=torch.long)
    hist[0, 0] = torch.tensor([1, 1, 6, 0, 77])   # foe 0 used dropped move 77 -> MUST zero
    hist[0, 1] = torch.tensor([10, 1, 6, -1, 15]) # foe 0 dropped item 15 -> MUST zero
    hist[0, 2] = torch.tensor([11, 1, 6, -1, 22]) # foe 0 kept ability 22 -> MUST preserve
    hist[0, 3] = torch.tensor([1, 0, 0, 6, 77])   # own mon 0 used move 77 -> MUST preserve

    out = mask_dropped_history(hist, orig, dropped)
    assert (out[0, 0] == 0).all()
    assert (out[0, 1] == 0).all()
    assert torch.equal(out[0, 2], hist[0, 2])
    assert torch.equal(out[0, 3], hist[0, 3])


def test_matrix_game_values_matches_solve_bayesian_nash():
    """Medium #7: vectorized _matrix_game_values matches single-world RM+."""
    rng = np.random.default_rng(123)
    games = [rng.uniform(-1.0, 1.0, size=(3, 4)), rng.uniform(-1.0, 1.0, size=(3, 4)), rng.uniform(-1.0, 1.0, size=(2, 2))]
    vec_vals = _matrix_game_values(games, iters=200)
    for g, v in zip(games, vec_vals):
        _, _, ref_v, _ = solve_bayesian_nash_rm_plus(g[None, :, :], iters=200)
        assert v == pytest.approx(ref_v, abs=1e-6)


def test_evaluate_rejects_unsupported_search_flags(monkeypatch):
    """Medium #12: evaluate.py explicitly rejects --opp-teams and --r05 with --search."""
    monkeypatch.setattr("sys.argv", ["ppk-eval", "ckpt.pt", "random", "--search", "--opp-teams", "meta"])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code != 0


def test_tournament_ledger_persists_cts_and_greedy_and_auto_cts(tmp_path):
    """Medium #14: TournamentLedger persists cts/greedy and auto-detects per-participant cts."""
    led = TournamentLedger(teams="random", cts=None, greedy=True)
    p1 = Participant("cts_bot", PolicyPlayer(_tiny_transformer(cts=True), "cpu"), kind="checkpoint", arch="transformer")
    p2 = Participant("random", "random", kind="builtin", arch="builtin")
    r = led.run_missing([p1, p2], battles_per_pair=2, rng=random.Random(1), envs=2, threads=1, cts=None)
    assert r["battles_played"] == 2
    out_p = tmp_path / "t.json"
    led.save(out_p)
    reloaded = TournamentLedger.load(out_p)
    assert reloaded.greedy is True
    assert reloaded.cts is None


def test_panel_average_empty_and_lying_test_mega_history():
    """Minors: panel.average([]) doesn't crash; lying_test swaps _EV_MEGA in history."""
    m, ci = average([])
    assert math.isnan(m) and math.isnan(ci)

    obs = StructuredObs.zeros((1,))
    obs.mon_ids[0, 6, 0] = 5
    obs.mon_feats[0, 6, MON_KNOWN_COL] = 1.0
    obs.history[0, 0] = np.array([4, 1, 6, -1, 10], dtype=np.int16)
    swapped = _swap_species_structured(obs, np.random.default_rng(7), mode="foe")
    assert swapped.mon_ids[0, 6, 0] != 5
    assert swapped.history[0, 0, 4] != 10


def test_species_eval_reproducible_with_same_seed(tmp_path):
    """Medium #16: evaluate_species seeds torch so stochastic greedy=False runs are reproducible."""
    ckpt = tmp_path / "tiny.pt"
    save_agent(ckpt, _tiny_transformer(cts=True), dex_vocab=None)
    r1 = evaluate_species(ckpt, opponent="random", teams="random", battles=4, envs=2, seed=42, device="cpu", threads=1)
    r2 = evaluate_species(ckpt, opponent="random", teams="random", battles=4, envs=2, seed=42, device="cpu", threads=1)
    assert r1["summary"] == r2["summary"]


def test_analyze_replays_auto_detects_cts(tmp_path, monkeypatch):
    """Medium #13: analyze_replays auto-detects CTS checkpoint and runs CTS-masked analysis."""
    monkeypatch.setattr("ppokemon_rl.agent.active_dex_vocab", lambda: None)
    raw = json.loads(
        (Path(__file__).resolve().parent.parent / "pools" / "teams_regmd.json").read_text(encoding="utf-8")
    )["teams"]
    teams = [item["team"] if isinstance(item, dict) else item for item in raw[:2]]
    rng = random.Random(19)
    replay_dir = tmp_path / "replays"
    replay_dir.mkdir()
    start = {"seed": f"sodium,{rng.randbytes(16).hex()}", "p1": {"team": teams[0]}, "p2": {"team": teams[1]}}
    mirror = Mirror(start)
    steps = 0
    while not mirror.env.done and steps < 40:
        l0, l1 = mirror.env.legal_choices(0), mirror.env.legal_choices(1)
        mirror.commit({"p1": rng.choice(l0) if l0 else None, "p2": rng.choice(l1) if l1 else None})
        steps += 1
    (replay_dir / "b0.json").write_text(
        json.dumps({
            "battle": "b0", "our_side": 0, "won": mirror.env.winner == "p1",
            "turns": mirror.env.turn, "record": mirror.record(),
        }),
        encoding="utf-8",
    )
    ckpt = tmp_path / "cts_tiny.pt"
    save_agent(ckpt, _tiny_transformer(cts=True), dex_vocab=None)
    res = analyze_dir(replay_dir, str(ckpt), device="cpu", loops=None, mc_rollouts=2, seed=1)
    assert res["battles"] == 1
    assert res["calibration"]["by_phase"]["all"]["n"] > 0


def test_search_rest_sleep_talk_not_misclassified_as_random_sleep():
    """Stage 1: Rest + Sleep Talk mon keeps deterministic Rest sleep while Sleep Powder is randomized."""
    t0 = [
        {"species": "Dondozo", "level": 50, "ability": "Unaware", "item": "Leftovers",
         "nature": "Impish", "evs": {"hp": 252, "def": 252, "spd": 4},
         "moves": ["Rest", "Sleep Talk", "Wave Crash", "Protect"]},
        {"species": "Dragonite", "level": 50, "ability": "Multiscale", "item": "Sitrus Berry",
         "nature": "Adamant", "evs": {"hp": 252, "atk": 252, "spd": 4},
         "moves": ["Protect", "Extreme Speed", "Dragon Claw", "Roost"]},
        {"species": "Incineroar", "level": 50, "ability": "Intimidate", "item": "Safety Goggles",
         "nature": "Careful", "evs": {"hp": 252, "spd": 252, "def": 4},
         "moves": ["Protect", "Fake Out", "Knock Off", "Flare Blitz"]},
        {"species": "Garchomp", "level": 50, "ability": "Rough Skin", "item": "Clear Amulet",
         "nature": "Jolly", "evs": {"atk": 252, "spe": 252, "hp": 4},
         "moves": ["Protect", "Earthquake", "Dragon Claw", "Swords Dance"]},
    ]
    t1 = [
        {"species": "Venusaur", "level": 50, "ability": "Overgrow", "item": "Focus Sash",
         "nature": "Timid", "evs": {"spa": 252, "spe": 252, "hp": 4},
         "moves": ["Sleep Powder", "Protect", "Sludge Bomb", "Energy Ball"]},
        {"species": "Incineroar", "level": 50, "ability": "Intimidate", "item": "Leftovers",
         "nature": "Careful", "evs": {"hp": 252, "spd": 252, "def": 4},
         "moves": ["Knock Off", "Protect", "Flare Blitz", "Parting Shot"]},
        {"species": "Dragonite", "level": 50, "ability": "Multiscale", "item": "Sitrus Berry",
         "nature": "Adamant", "evs": {"hp": 252, "atk": 252, "spd": 4},
         "moves": ["Protect", "Extreme Speed", "Dragon Claw", "Roost"]},
        {"species": "Garchomp", "level": 50, "ability": "Rough Skin", "item": "Clear Amulet",
         "nature": "Jolly", "evs": {"atk": 252, "spe": 252, "hp": 4},
         "moves": ["Protect", "Earthquake", "Dragon Claw", "Swords Dance"]},
    ]

    # 1. Rest alone -> Sleep Talk (which overwrites lastMove="sleeptalk", lastMoveUsed="wavecrash")
    env = ppk_py.Env("1,2,3,4", t0, t1)
    env.step("team 1, 2, 3, 4", "team 1, 2, 3, 4")
    env.step("move sleeptalk, move protect", "move protect, move knockoff +1")
    env.step("move rest, move protect", "move protect, move protect")
    st_rest = env.omniscient_state()
    dondozo_rest = st_rest["sides"][0]["mons"][0]
    assert dondozo_rest["status"] == "slp"
    assert _is_rest_sleep(dondozo_rest)
    assert not _state_has_hidden_counters(st_rest)

    env.step("move sleeptalk, move protect", "move protect, move protect")
    st_talk = env.omniscient_state()
    dondozo_talk = st_talk["sides"][0]["mons"][0]
    assert dondozo_talk["status"] == "slp"
    assert dondozo_talk["lastMove"] == "sleeptalk"
    assert dondozo_talk["lastMoveUsed"] != "rest"
    assert _is_rest_sleep(dondozo_talk)
    assert not _state_has_hidden_counters(st_talk)

    orig_ss = dict(dondozo_talk["statusState"])
    _resample_hidden_counters(st_talk, random.Random(0))
    assert st_talk["sides"][0]["mons"][0]["statusState"] == orig_ss

    # 2. Regular sleep (Sleep Powder) is still detected and resampled even when Sleep Talk is used
    fake_powder_sleeptalk = {
        "fainted": False,
        "status": "slp",
        "lastMove": "sleeptalk",
        "lastMoveUsed": "wavecrash",
        "statusState": {"packed": "deadbeef", "startTime": 3, "time": 2},
        "moves": [{"id": "rest", "pp": 8, "maxpp": 8, "used": False}, {"id": "sleeptalk", "pp": 11, "maxpp": 12, "used": True}],
        "volatiles": [],
    }
    assert not _is_rest_sleep(fake_powder_sleeptalk)
    st_powder = {"sides": [{"mons": [fake_powder_sleeptalk]}, {"mons": []}]}
    assert _state_has_hidden_counters(st_powder)
    _resample_hidden_counters(st_powder, random.Random(42))
    assert "packed" not in st_powder["sides"][0]["mons"][0]["statusState"]
