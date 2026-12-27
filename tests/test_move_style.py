"""Unit and integration tests for move-style classification and tracking (`move_style.py`)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import ppk_py
import pytest

from ppokemon_rl.agent import Agent, AgentConfig
from ppokemon_rl.analyze_replays import analyze_dir
from ppokemon_rl.arena import Arena, PolicyPlayer, RandomPlayer, merge_match_results
from ppokemon_rl.dashboard import RunStore
from ppokemon_rl.evaluate import play_match
from ppokemon_rl.move_style import (
    STYLE_ATTACK,
    STYLE_BOOST,
    STYLE_PROTECT,
    STYLE_SUPPORT,
    MoveStyleCounter,
    format_style_table,
    merge_move_style_dicts,
    move_style_tables,
)
from ppokemon_rl.ppo import Config as PPOConfig
from ppokemon_rl.ppo import collect
from ppokemon_rl.search import MatrixSearcher, SearchConfig, eval_search_match
from ppokemon_rl.showdown import Mirror, merge_showdown_worker_outputs


def _load_regmd_teams(n: int = 8) -> list[list[dict]]:
    raw = json.loads((Path(__file__).resolve().parent.parent / "pools" / "teams_regmd.json").read_text(encoding="utf-8"))["teams"]
    out: list[list[dict]] = []
    for item in raw[:n]:
        out.append(item["team"] if isinstance(item, dict) else item)
    return out


def _assert_counter_invariants(c: MoveStyleCounter) -> None:
    assert c.turns > 0
    assert c.slots >= c.turns
    assert c.attack + c.protect + c.boost + c.support + c.switch == c.slots
    assert c.attack <= c.attack_avail
    assert c.protect <= c.protect_avail
    assert c.boost <= c.boost_avail
    assert c.support <= c.support_avail
    assert c.switch <= c.switch_avail
    assert c.spread <= c.attack
    assert c.pivot <= c.pivot_avail
    assert c.fake_out <= c.fake_out_avail
    assert c.mega <= c.mega_avail <= c.turns
    assert c.double_protect <= c.double_protect_avail <= c.turns
    assert c.double_switch <= c.double_switch_avail <= c.turns
    assert c.focus_fire <= c.focus_fire_opp <= c.turns
    r = c.rates()
    primary_sum = sum(r[k] for k in ("attack", "protect", "boost", "support", "switch") if r[k] is not None)
    assert primary_sum == pytest.approx(1.0, abs=0.002)


def test_move_style_classification_taxonomy():
    tables = move_style_tables()

    def _check(name: str, expected_style: int, *, spread: bool = False, pivot: bool = False, fake_out: bool = False):
        mid = ppk_py.dex_lookup("move", name)
        assert mid is not None and mid > 0, f"{name} missing from dex"
        assert int(tables.style[mid]) == expected_style, f"{name}: got {tables.style[mid]}, expected {expected_style}"
        assert bool(tables.is_spread[mid]) is spread, f"{name}: spread mismatch"
        assert bool(tables.is_pivot[mid]) is pivot, f"{name}: pivot mismatch"
        assert bool(tables.is_fake_out[mid]) is fake_out, f"{name}: fake_out mismatch"

    # Attacks (single, spread, pivot, Fake Out)
    _check("thunderbolt", STYLE_ATTACK)
    _check("closecombat", STYLE_ATTACK)
    _check("rockslide", STYLE_ATTACK, spread=True)
    _check("heatwave", STYLE_ATTACK, spread=True)
    _check("earthquake", STYLE_ATTACK, spread=True)
    _check("uturn", STYLE_ATTACK, pivot=True)
    _check("voltswitch", STYLE_ATTACK, pivot=True)
    _check("fakeout", STYLE_ATTACK, fake_out=True)

    # Protect / Guard
    for nm in ("protect", "detect", "spikyshield", "wideguard", "quickguard", "endure"):
        _check(nm, STYLE_PROTECT)

    # Boost / Setup
    for nm in ("swordsdance", "nastyplot", "calmmind", "dragondance", "bulkup", "coil", "irondefense", "bellydrum"):
        _check(nm, STYLE_BOOST)

    # Support / Status
    for nm in ("tailwind", "trickroom", "followme", "ragepowder", "helpinghand", "willowisp", "spore", "taunt", "encore", "recover", "auroraveil", "haze"):
        _check(nm, STYLE_SUPPORT)
    _check("partingshot", STYLE_SUPPORT, pivot=True)


def test_mirror_and_replay_analyzer_exact_parity(tmp_path: Path):
    teams = _load_regmd_teams(4)
    rng = random.Random(123)
    mirror_ours = MoveStyleCounter()
    mirror_opp = MoveStyleCounter()

    for b in range(4):
        t1, t2 = teams[b % len(teams)], teams[(b + 1) % len(teams)]
        seed = f"sodium,{rng.randbytes(16).hex()}"
        our_side = b % 2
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

        mirror_ours.merge(mirror.style[our_side])
        mirror_opp.merge(mirror.style[1 - our_side])

        won = (mirror.env.winner == f"p{our_side + 1}") if mirror.env.winner else False
        (tmp_path / f"battle-{b}.json").write_text(
            json.dumps({
                "battle": f"battle-{b}",
                "our_side": our_side,
                "won": won,
                "turns": mirror.env.turn,
                "record": mirror.record(),
            }),
            encoding="utf-8",
        )

    _assert_counter_invariants(mirror_ours)
    _assert_counter_invariants(mirror_opp)

    res = analyze_dir(tmp_path, style_only=True)
    assert res["battles"] == 4
    assert res["move_style"]["ours"]["counts"] == mirror_ours.counts_dict()
    assert res["move_style"]["opponent"]["counts"] == mirror_opp.counts_dict()

    table = format_style_table(mirror_ours, mirror_opp, ours_label="ppk", opp_label="hibiki")
    assert "Move Style" in table
    assert "Protect" in table
    assert "Boost / Setup" in table


def test_merge_move_style_across_showdown_workers(tmp_path: Path):
    c1_ours = MoveStyleCounter(turns=10, slots=20, attack=10, protect=4, boost=2, support=2, switch=2,
                               attack_avail=20, protect_avail=10, boost_avail=5, support_avail=10, switch_avail=20)
    c1_opp = MoveStyleCounter(turns=10, slots=20, attack=14, protect=2, boost=0, support=2, switch=2,
                              attack_avail=20, protect_avail=10, boost_avail=5, support_avail=10, switch_avail=20)
    c2_ours = MoveStyleCounter(turns=5, slots=10, attack=6, protect=1, boost=1, support=1, switch=1,
                               attack_avail=10, protect_avail=5, boost_avail=5, support_avail=5, switch_avail=10)
    c2_opp = MoveStyleCounter(turns=5, slots=10, attack=5, protect=3, boost=0, support=1, switch=1,
                              attack_avail=10, protect_avail=5, boost_avail=5, support_avail=5, switch_avail=10)

    w1 = tmp_path / "w1"
    w2 = tmp_path / "w2"
    w1.mkdir()
    w2.mkdir()
    (w1 / "battles.jsonl").write_text(json.dumps({"battle": "b1", "won": True, "turns": 5, "failure": None}) + "\n")
    (w2 / "battles.jsonl").write_text(json.dumps({"battle": "b2", "won": False, "turns": 5, "failure": None}) + "\n")
    (w1 / "summary.json").write_text(json.dumps({
        "counted": 1, "wins": 1, "losses": 0, "ties": 0, "desyncs": 0, "seconds": 1.0,
        "move_style": {"ours": c1_ours.to_dict(), "opponent": c1_opp.to_dict()},
    }))
    (w2 / "summary.json").write_text(json.dumps({
        "counted": 1, "wins": 0, "losses": 1, "ties": 0, "desyncs": 0, "seconds": 1.0,
        "move_style": {"ours": c2_ours.to_dict(), "opponent": c2_opp.to_dict()},
    }))

    out = tmp_path / "merged"
    out.mkdir()
    merged = merge_showdown_worker_outputs(
        out,
        [w1, w2],
        [{"worker": 1, "opponent": "hibiki1", "rc": 0}, {"worker": 2, "opponent": "hibiki2", "rc": 0}],
        wall_s=1.2,
    )
    assert "move_style" in merged
    assert merged["move_style"]["ours"]["counts"]["slots"] == 30
    assert merged["move_style"]["ours"]["counts"]["protect"] == 5
    assert merged["move_style"]["ours"]["rates"]["protect_avail"] == pytest.approx(5 / 15, abs=1e-4)
    assert merged["move_style"]["opponent"]["counts"]["protect"] == 5

    # Also test Arena's `merge_match_results` merges move_style cleanly.
    m_res = merge_match_results([
        {"wins": 1, "losses": 0, "draws": 0, "panics": 0, "move_style": {"ours": c1_ours.to_dict()}},
        {"wins": 0, "losses": 1, "draws": 0, "panics": 0, "move_style": {"ours": c2_ours.to_dict()}},
    ])
    assert m_res["move_style"]["ours"]["counts"]["slots"] == 30
    assert m_res["move_style"]["ours"]["rates"]["boost_avail"] == pytest.approx(3 / 10, abs=1e-4)
    assert merge_move_style_dicts([None, {}]) is None


def test_play_match_and_search_eval_track_style():
    teams = _load_regmd_teams(6)
    pool = ppk_py.TeamPool(teams)

    a = RandomPlayer(random.Random(10))
    b = RandomPlayer(random.Random(20))

    # External player vs external player -> both `ours` and `opponent` styles recorded
    r_ext = play_match(a, b, battles=4, rng=random.Random(30), envs=2, max_decisions=120,
                       team_pool=pool, threads=1, paired=True, track_style=True)
    assert "move_style" in r_ext
    assert "ours" in r_ext["move_style"] and "opponent" in r_ext["move_style"]
    _assert_counter_invariants(MoveStyleCounter.from_counts(r_ext["move_style"]["ours"]["counts"]))
    _assert_counter_invariants(MoveStyleCounter.from_counts(r_ext["move_style"]["opponent"]["counts"]))

    # External player vs built-in Rust heuristic -> `ours` style recorded
    r_bi = play_match(a, "simple_heuristics", battles=4, rng=random.Random(31), envs=2, max_decisions=120,
                      team_pool=pool, threads=1, paired=True, track_style=True)
    assert "move_style" in r_bi and "ours" in r_bi["move_style"]
    _assert_counter_invariants(MoveStyleCounter.from_counts(r_bi["move_style"]["ours"]["counts"]))

    # Search eval vs PolicyPlayer -> both `ours` and `opponent` styles recorded
    agent = Agent(AgentConfig(arch="mlp", hidden=32, pair_dim=8))
    opp_player = PolicyPlayer(agent, "cpu", greedy=False)
    scfg = SearchConfig(top_k=3, opp_top_k=3, seeds=1, worlds=1, threads=1, depth2_max_alive=0)
    searcher = MatrixSearcher(agent, "cpu", scfg, rng=random.Random(7))
    r_search = eval_search_match(
        searcher, opp_player, battles=2, rng=random.Random(32),
        team_pool=pool, max_decisions=60, paired=True, track_style=True,
    )
    assert "move_style" in r_search
    assert "ours" in r_search["move_style"] and "opponent" in r_search["move_style"]
    _assert_counter_invariants(MoveStyleCounter.from_counts(r_search["move_style"]["ours"]["counts"]))
    _assert_counter_invariants(MoveStyleCounter.from_counts(r_search["move_style"]["opponent"]["counts"]))


def test_ppo_collect_and_dashboard_expose_move_style(tmp_path: Path):
    teams = _load_regmd_teams(6)
    pool = ppk_py.TeamPool(teams)
    agent = Agent(AgentConfig(arch="mlp", hidden=32, pair_dim=8))
    learner = PolicyPlayer(agent, "cpu", greedy=False)
    arena = Arena(4, lambda k: (learner, learner), random.Random(5), max_decisions=120, team_pool=pool, threads=1)
    cfg = PPOConfig(rounds=12, envs=4, device="cpu", amp=False)

    _, stats = collect(arena, learner, cfg)
    for k in ("style_attack", "style_protect", "style_boost", "style_support", "style_switch"):
        assert k in stats, f"missing {k} in collect stats"
    primary_sum = sum(stats[k] for k in ("style_attack", "style_protect", "style_boost", "style_support", "style_switch"))
    assert primary_sum == pytest.approx(1.0, abs=0.002)

    # Verify dashboard loads `style_*` series and Showdown `move_style` cleanly
    run_dir = tmp_path / "run-style"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps({"config": {"run": "run-style", "updates": 10}}))
    (run_dir / "metrics.jsonl").write_text(json.dumps({"update": 1, "decisions": 100, **stats}) + "\n")

    sd_dir = tmp_path / "showdown-run-style-hibiki"
    sd_dir.mkdir()
    (sd_dir / "config.json").write_text(json.dumps({"checkpoint": "runs/run-style/latest.pt", "opponent": "hibiki"}))
    (sd_dir / "summary.json").write_text(json.dumps({
        "battles": 10, "counted": 10, "wins": 6, "losses": 4, "ties": 0, "desyncs": 0,
        "win_rate": 0.6, "ci95": 0.3, "seconds": 5.0,
        "move_style": {
            "ours": MoveStyleCounter(turns=10, slots=20, attack=12, protect=4, boost=1, support=2, switch=1,
                                     attack_avail=20, protect_avail=10, boost_avail=4, support_avail=8, switch_avail=18).to_dict(),
            "opponent": MoveStyleCounter(turns=10, slots=20, attack=15, protect=2, boost=1, support=1, switch=1,
                                         attack_avail=20, protect_avail=10, boost_avail=4, support_avail=8, switch_avail=18).to_dict(),
        },
    }))

    store = RunStore(tmp_path)
    detail = store.get_run("run-style")
    assert detail is not None
    assert detail["series"]["style_attack"] == [stats["style_attack"]]
    assert detail["latest"]["style_protect"] == stats["style_protect"]

    listing = store.list_all()
    assert len(listing["showdown"]) == 1
    ms = listing["showdown"][0]["summary"]["move_style"]
    assert ms["ours"]["rates"]["protect_avail"] == pytest.approx(0.4)
    assert ms["opponent"]["rates"]["protect_avail"] == pytest.approx(0.2)


def test_round_decisions_matches_env_choice_parity():
    """Verify Arena `record_round_decisions` matches `record_env_choice` bit-for-bit on the same battle."""
    from ppokemon_rl.actions import encode_env_actions
    from ppokemon_rl.arena import RoundDecisions

    teams = _load_regmd_teams(4)
    rng = random.Random(999)
    seed = f"sodium,{rng.randbytes(16).hex()}"
    env = ppk_py.Env(seed, teams[0], teams[1])

    c_str = MoveStyleCounter()
    c_vec = MoveStyleCounter()
    steps = 0
    while not env.done and steps < 60:
        l0, l1 = env.legal_choices(0), env.legal_choices(1)
        idx0 = rng.randrange(len(l0)) if l0 else -1
        idx1 = rng.randrange(len(l1)) if l1 else -1
        ch0 = l0[idx0] if l0 else None
        ch1 = l1[idx1] if l1 else None

        if l0:
            obs0 = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
            comps0 = encode_env_actions(env, 0, obs0)
            c_str.record_env_choice(env, 0, ch0)
            rd = RoundDecisions(
                slots=np.array([0], dtype=np.int64),
                obs=obs0[None],
                comps=[comps0],
                actions=np.array([idx0], dtype=np.int32),
                extra={},
            )
            c_vec.record_round_decisions(rd)

        env.step(ch0, ch1)
        steps += 1

    assert c_str.turns > 0
    assert c_vec.counts_dict() == c_str.counts_dict()

