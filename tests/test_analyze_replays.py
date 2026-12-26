"""Tests for replay forensics calibration and peak-lead MC verification (`analyze_replays.py`)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch

from ppokemon_rl import auxiliary
from ppokemon_rl.agent import AgentConfig, make_agent, save_agent
from ppokemon_rl.analyze_replays import (
    analyze_dir,
    classify_lead_loss,
    compute_calibration_stats,
    compute_confidence_buckets,
)
from ppokemon_rl.showdown import Mirror


def test_compute_calibration_stats_and_buckets():
    # Empty input
    empty = compute_calibration_stats([], [])
    assert empty["n"] == 0
    assert empty["bce"] is None
    assert empty["lead_n"] == 0

    # V = [+0.6, +0.4, 0.0, -0.6] -> pred_p = [0.8, 0.7, 0.5, 0.2]
    vals = [0.6, 0.4, 0.0, -0.6]
    outcomes = [1.0, 0.0, 1.0, 0.0]
    st = compute_calibration_stats(vals, outcomes, lead_thresh=0.25)
    assert st["n"] == 4
    assert st["pred_wr"] == pytest.approx(0.55)
    assert st["actual_wr"] == pytest.approx(0.50)
    assert st["bias"] == pytest.approx(0.05)

    expected_bce = -(
        math.log(0.8) + math.log(0.3) + math.log(0.5) + math.log(0.8)
    ) / 4.0
    assert st["bce"] == pytest.approx(expected_bce, abs=1e-6)
    expected_brier = ((0.8 - 1) ** 2 + (0.7 - 0) ** 2 + (0.5 - 1) ** 2 + (0.2 - 0) ** 2) / 4.0
    assert st["brier"] == pytest.approx(expected_brier, abs=1e-6)

    # Lead subset (V >= +0.25): [+0.6, +0.4] -> pred=0.75, actual=0.50, bias=+0.25
    assert st["lead_n"] == 2
    assert st["lead_pred_wr"] == pytest.approx(0.75)
    assert st["lead_actual_wr"] == pytest.approx(0.50)
    assert st["lead_bias"] == pytest.approx(0.25)

    buckets = compute_confidence_buckets(vals, outcomes)
    assert sum(b["n"] for b in buckets) == len(vals)
    by_label = {b["label"]: b for b in buckets}
    assert by_label["V <= -0.50"]["n"] == 1
    assert by_label["[-0.25, +0.25)"]["n"] == 1
    assert by_label["[+0.25, +0.50)"]["n"] == 1
    assert by_label["V >= +0.50"]["n"] == 1


def test_classify_lead_loss():
    assert classify_lead_loss(0.35, lead_thresh=0.25) == "confirmed_throw"
    assert classify_lead_loss(0.25, lead_thresh=0.25) == "confirmed_throw"
    assert classify_lead_loss(0.15, lead_thresh=0.25) == "mild_lead"
    assert classify_lead_loss(0.04, lead_thresh=0.25) == "phantom_lead"
    assert classify_lead_loss(-0.40, lead_thresh=0.25) == "phantom_lead"


def test_analyze_dir_peak_mc_and_phase_calibration(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.setattr("ppokemon_rl.agent.active_dex_vocab", lambda: None)
    raw = json.loads(
        (Path(__file__).resolve().parent.parent / "pools" / "teams_regmd.json").read_text(encoding="utf-8")
    )["teams"]
    teams = [item["team"] if isinstance(item, dict) else item for item in raw[:4]]
    rng = random.Random(77)

    replay_dir = tmp_path / "replays"
    replay_dir.mkdir()
    for b in range(4):
        t1, t2 = teams[b % len(teams)], teams[(b + 1) % len(teams)]
        seed = f"sodium,{rng.randbytes(16).hex()}"
        start = {"seed": seed, "p1": {"team": t1}, "p2": {"team": t2}}
        mirror = Mirror(start)
        steps = 0
        while not mirror.env.done and steps < 60:
            l0 = mirror.env.legal_choices(0)
            l1 = mirror.env.legal_choices(1)
            c0 = rng.choice(l0) if l0 else None
            c1 = rng.choice(l1) if l1 else None
            mirror.commit({"p1": c0, "p2": c1})
            steps += 1
        # Force at least two losses and two wins from our_side perspective
        winner_side = 0 if mirror.env.winner == "p1" else 1
        our_side = winner_side if b < 2 else (1 - winner_side)
        won = (mirror.env.winner == f"p{our_side + 1}") if mirror.env.winner else False
        (replay_dir / f"battle-{b}.json").write_text(
            json.dumps({
                "battle": f"battle-{b}",
                "our_side": our_side,
                "won": won,
                "turns": mirror.env.turn,
                "record": mirror.record(),
            }),
            encoding="utf-8",
        )

    # Save a tiny transformer checkpoint on CPU
    cfg = AgentConfig(
        arch="transformer",
        d_model=16,
        n_heads=2,
        prelude_layers=1,
        core_layers=1,
        postlude_layers=0,
        loops=1,
        pair_dim=8,
        aux=auxiliary.parse_heads("opp"),
    )
    agent = make_agent(cfg)
    ckpt_path = tmp_path / "tiny.pt"
    save_agent(ckpt_path, agent, dex_vocab=None)

    res = analyze_dir(
        replay_dir,
        str(ckpt_path),
        device="cpu",
        loops=1,
        mc_rollouts=4,
        lead_thresh=-1.0,  # guarantee losses enter peak-MC verification regardless of random init
        show_losses=2,
        seed=3,
    )
    out = capsys.readouterr().out

    assert res["battles"] == 4
    assert res["losses"] >= 2

    by_phase = res["calibration"]["by_phase"]
    total_phase_n = by_phase["early"]["n"] + by_phase["mid"]["n"] + by_phase["late"]["n"]
    assert total_phase_n == by_phase["all"]["n"]
    assert by_phase["all"]["n"] > 0
    assert 0.0 <= by_phase["all"]["brier"] <= 1.0
    assert by_phase["all"]["bce"] >= 0.0
    assert sum(b["n"] for b in res["calibration"]["confidence_all"]) == by_phase["all"]["n"]
    assert sum(b["n"] for b in res["calibration"]["confidence_early"]) == by_phase["early"]["n"]

    ld = res["lead_diagnosis"]
    assert ld["n_lead_losses"] == res["losses"]
    assert ld["confirmed_throw"] + ld["mild_lead"] + ld["phantom_lead"] == res["losses"]
    assert ld["peak_v_mean"] is not None
    assert ld["peak_mc_mean"] is not None
    assert "1b. Peak-Lead Verification" in out
    assert "1c. Value Calibration by Game Phase" in out
