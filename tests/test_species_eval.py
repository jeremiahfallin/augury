"""Tests for `ppokemon_rl.species_eval` (`ppk-species`)."""

from __future__ import annotations

import pytest

from ppokemon_rl.agent import AgentConfig, make_agent, save_agent
from ppokemon_rl.species_eval import BattleSpeciesSample, aggregate_species_stats, evaluate_species


def test_aggregate_species_stats_excludes_mirrors_and_ranks_impact():
    catalog = {
        1: {"id": "incineroar", "name": "Incineroar", "types": ["Fire", "Dark"], "bst": 530},
        2: {"id": "fluttermane", "name": "Flutter Mane", "types": ["Ghost", "Fairy"], "bst": 570},
        3: {"id": "magikarp", "name": "Magikarp", "types": ["Water"], "bst": 200},
        4: {"id": "amoonguss", "name": "Amoonguss", "types": ["Grass", "Poison"], "bst": 464},
        5: {"id": "rillaboom", "name": "Rillaboom", "types": ["Grass"], "bst": 530},
        6: {"id": "urshifu", "name": "Urshifu", "types": ["Fighting", "Water"], "bst": 550},
        7: {"id": "pikachu", "name": "Pikachu", "types": ["Electric"], "bst": 320},
    }

    samples: list[BattleSpeciesSample] = []
    # 40 non-mirror games: team A (with Incineroar + Flutter) beats team B (with Magikarp + Pikachu).
    # Model also rates team A high (v_tp = +0.4 -> 70% pred WR), while team B gets -0.4 (30% pred WR).
    # Amoonguss appears on BOTH teams (mirror!) -> should have 0 non-mirror games, still tracks bring%.
    for _ in range(40):
        samples.append(BattleSpeciesSample(
            own_species=(1, 2, 4, 5, 6),
            foe_species=(3, 7, 4, 5, 6),
            brought_species=(1, 2, 4, 5),
            lead_species=(1, 2),
            v_tp=0.4,
            v_t1=0.5,
            outcome=1.0,
        ))
        samples.append(BattleSpeciesSample(
            own_species=(3, 7, 4, 5, 6),
            foe_species=(1, 2, 4, 5, 6),
            brought_species=(4, 5, 6, 7),
            lead_species=(4, 5),
            v_tp=-0.4,
            v_t1=-0.5,
            outcome=0.0,
        ))

    res = aggregate_species_stats(samples, catalog, ridge_alpha=5.0)
    by_id = {r["id"]: r for r in res["species"]}

    assert res["summary"]["samples"] == 80
    assert res["summary"]["overall_wr"] == pytest.approx(0.5)
    assert res["summary"]["overall_pred_wr"] == pytest.approx(0.5)

    incin = by_id["incineroar"]
    assert incin["non_mirror_games"] == 40
    assert incin["win_rate"] == pytest.approx(1.0)
    assert incin["model_pred_wr"] == pytest.approx(0.7)
    assert incin["val_gap_pp"] == pytest.approx(-30.0)  # underrated (actual 100% vs model 70%)
    assert incin["bring_rate"] == pytest.approx(1.0)
    assert incin["lead_rate"] == pytest.approx(1.0)
    assert incin["vs_win_rate"] == pytest.approx(0.0)
    assert incin["model_impact_pp"] == pytest.approx(4.923, abs=0.1)
    assert incin["actual_impact_pp"] == pytest.approx(12.308, abs=0.1)

    karp = by_id["magikarp"]
    assert karp["non_mirror_games"] == 40
    assert karp["win_rate"] == pytest.approx(0.0)
    assert karp["model_pred_wr"] == pytest.approx(0.3)
    assert karp["val_gap_pp"] == pytest.approx(30.0)   # overrated (model 30% vs actual 0%)
    assert karp["bring_rate"] == pytest.approx(0.0)
    assert karp["vs_win_rate"] == pytest.approx(1.0)
    assert karp["model_impact_pp"] == pytest.approx(-4.923, abs=0.1)

    # Mirror-only species has 0 non-mirror games, 80 total games, 100% bring rate, ~0 impact
    amoon = by_id["amoonguss"]
    assert amoon["games"] == 80
    assert amoon["non_mirror_games"] == 0
    assert amoon["win_rate"] is None
    assert amoon["bring_rate"] == pytest.approx(1.0)
    assert abs(amoon["model_impact_pp"]) < 1e-6


def test_evaluate_species_end_to_end_movepool_checkpoint(tmp_path):
    cfg = AgentConfig(
        arch="transformer",
        d_model=32,
        n_heads=2,
        prelude_layers=0,
        core_layers=1,
        loops=1,
        ffn_mult=2.0,
        pair_dim=8,
        cts=True,
        species_mode="movepool",
        value_mode="bce",
    )
    model = make_agent(cfg)
    ckpt_path = tmp_path / "tiny_movepool.pt"
    save_agent(ckpt_path, model)

    report = evaluate_species(
        ckpt_path,
        opponent="self",
        teams="random",
        battles=8,
        envs=4,
        seed=42,
        device="cpu",
    )
    assert report["battles"] == 8
    assert report["species_mode"] == "movepool"
    assert report["cts"] is True
    assert report["summary"]["samples"] == 16  # 2 sides per self-play battle
    assert len(report["species"]) > 0
    row = report["species"][0]
    for key in (
        "species_id", "name", "types", "games", "non_mirror_games",
        "win_rate", "model_pred_wr", "model_impact_pp", "actual_impact_pp",
        "bring_rate", "lead_rate", "vs_win_rate",
    ):
        assert key in row

    # Also verify builtin opponent branch (paired matchups vs simple_heuristics)
    report_h = evaluate_species(
        ckpt_path,
        opponent="heuristic",
        teams="random",
        battles=4,
        envs=2,
        seed=99,
        device="cpu",
    )
    assert report_h["battles"] == 4
    assert report_h["opponent"] == "simple_heuristics"
    assert report_h["summary"]["samples"] == 4
    assert len(report_h["species"]) > 0
