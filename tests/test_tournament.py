import json
import math
import random

import pytest
import torch

from ppokemon_rl.agent import Agent, AgentConfig, make_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.tournament import Participant, TournamentLedger, format_standings, solve_bradley_terry


def test_bradley_terry_known_odds_and_extremes():
    # B beats A ~75.97% (+200 Elo), C beats B ~75.97% (+200 Elo => +400 vs A)
    p200 = 1.0 / (1.0 + 10.0 ** (-200.0 / 400.0))
    p400 = 1.0 / (1.0 + 10.0 ** (-400.0 / 400.0))
    n = 1000.0
    results = {
        ("B", "A"): (p200 * n, n),
        ("C", "B"): (p200 * n, n),
        ("C", "A"): (p400 * n, n),
    }
    rat = solve_bradley_terry(["A", "B", "C"], results, anchor="A", anchor_elo=1000.0)
    assert rat["A"]["elo"] == pytest.approx(1000.0, abs=0.1)
    assert rat["A"]["ci95"] == 0.0
    assert rat["B"]["elo"] == pytest.approx(1200.0, abs=1.5)
    assert rat["C"]["elo"] == pytest.approx(1400.0, abs=1.5)
    assert 0.0 < rat["B"]["ci95"] < 50.0 and 0.0 < rat["C"]["ci95"] < 60.0

    # Undefeated / winless players stay strictly finite (weak prior regularization)
    ext = solve_bradley_terry(["A", "B", "C"], {("B", "A"): (200.0, 200.0), ("C", "B"): (200.0, 200.0)}, anchor="A")
    assert all(math.isfinite(v["elo"]) and math.isfinite(v["ci95"]) for v in ext.values())
    assert ext["C"]["elo"] > ext["B"]["elo"] > ext["A"]["elo"] == 1000.0


def test_tournament_ledger_mixed_arch_incremental_and_roundtrip(tmp_path):
    torch.manual_seed(0)
    mlp = Agent(AgentConfig(hidden=64, pokemon_dim=32, pair_dim=16))
    xf = make_agent(AgentConfig(arch="transformer", d_model=64, n_heads=4, prelude_layers=1, core_layers=1, loops=2, pair_dim=16))

    p_rnd = Participant("random", "random", kind="builtin", arch="builtin")
    p_heur = Participant("simple_heuristics", "simple_heuristics", kind="builtin", arch="builtin")
    p_mlp = Participant("mlp_v1", PolicyPlayer(mlp, "cpu"), kind="anchor", arch="mlp")
    p_xf = Participant("xf_v1", PolicyPlayer(xf, "cpu"), kind="milestone", arch="transformer", meta={"update": 100})

    ledger = TournamentLedger(teams="random")
    rng = random.Random(7)

    # Round 1: 3 participants (random, simple_heuristics, mlp_v1)
    r1 = ledger.run_missing([p_rnd, p_heur, p_mlp], battles_per_pair=8, rng=rng, envs=4, threads=2, update=100, elapsed_s=60.0)
    assert r1["pairs_played"] == 3  # (random vs heur), (random vs mlp), (heur vs mlp)
    assert r1["battles_played"] == 24

    # Re-running with same participants plays 0 new battles (cached!)
    r_dup = ledger.run_missing([p_rnd, p_heur, p_mlp], battles_per_pair=8, rng=rng, envs=4, threads=2)
    assert r_dup["pairs_played"] == 0 and r_dup["battles_played"] == 0

    # Round 2: add LoopedEntityTransformer -> plays ONLY the 3 new pairs involving xf_v1!
    r2 = ledger.run_missing([p_rnd, p_heur, p_mlp, p_xf], battles_per_pair=8, rng=rng, envs=4, threads=2, update=200, elapsed_s=120.0)
    assert r2["pairs_played"] == 3 and r2["battles_played"] == 24

    out_path = tmp_path / "tournament.json"
    ledger.save(out_path)
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    # Strict JSON check (no NaN / Inf)
    json.dumps(raw, allow_nan=False)
    assert len(raw["standings"]) == 4
    assert len(raw["matrix"]) == 4 and len(raw["matrix"][0]) == 4
    assert len(raw["history"]) == 2
    assert "Tournament standings" in format_standings(raw)

    # Reload roundtrip preserves matches, history, and standings
    reloaded = TournamentLedger.load(out_path)
    assert reloaded.to_dict()["standings"] == raw["standings"]
    assert len(reloaded.history) == 2
