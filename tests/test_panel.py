"""Fixed-panel evaluation (`ppk-panel`): pinned opponents, fair comparisons, cached matches, drop check."""

import json
import math
from dataclasses import asdict

import pytest
import torch

from ppokemon_rl import panel as panel_mod
from ppokemon_rl.agent import AgentConfig, make_agent
from ppokemon_rl.engine import PROJECT_DIR
from ppokemon_rl.panel import (
    PanelRunner,
    average,
    build_panel_teams,
    change,
    file_sha256,
    load_panel,
    main,
    match_rng,
    teams_fingerprint,
)
from ppokemon_rl.teams import load_teams_json

REGMD = PROJECT_DIR / "pools" / "teams_regmd.json"


def _save_tiny_agent(path, seed):
    torch.manual_seed(seed)
    config = AgentConfig(arch="transformer", d_model=32, n_heads=2, prelude_layers=1, core_layers=1,
                         loops=1, pair_dim=8, cts=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"agent_config": asdict(config), "model": make_agent(config).state_dict()}, path)
    return path


def _write_panel(root, **overrides):
    """A small panel of two tiny checkpoints, the heuristic bot and two pools."""
    members = []
    for seed, name in enumerate(("old", "new")):
        path = _save_tiny_agent(root / "runs" / name / "latest.pt", seed)
        members.append({"name": name, "path": str(path), "sha256": file_sha256(path)})
    data = {
        "name": "tiny", "battles": 4, "seed": 5, "greedy": True, "cts": True, "pool_size": 24,
        "compare_to": ["new"], "members": members, "baselines": ["simple_heuristics"],
        "pools": [
            {"name": "random", "teams": "random", "in_training": False},
            {"name": "first20", "teams": str(REGMD), "rows": [0, 20], "in_training": True},
        ],
    } | overrides
    path = root / "panel.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _result(win_rate, ci95):
    return {"win_rate": win_rate, "ci95": ci95, "battles": 1000}


# --- The panel file -------------------------------------------------------------------------

def test_a_member_whose_file_changed_is_refused(tmp_path):
    path = _write_panel(tmp_path)
    load_panel(path)  # as pinned: fine
    _save_tiny_agent(tmp_path / "runs" / "old" / "latest.pt", seed=99)
    with pytest.raises(ValueError, match="old"):
        load_panel(path)


def test_a_missing_member_is_named_with_its_path(tmp_path):
    path = _write_panel(tmp_path)
    (tmp_path / "runs" / "new" / "latest.pt").unlink()
    with pytest.raises(FileNotFoundError, match=r"new.*latest\.pt"):
        load_panel(path)


def test_the_committed_regmd_panel_is_consistent():
    data = json.loads((PROJECT_DIR / "panels" / "regmd.json").read_text(encoding="utf-8"))
    names = [m["name"] for m in data["members"]]
    assert len(set(names)) == len(names) and set(data["compare_to"]) <= set(names)
    assert all(len(m["sha256"]) == 64 for m in data["members"])
    assert data["battles"] >= 1000 and data["battles"] % 2 == 0
    pools = {p["name"]: p for p in data["pools"]}
    assert pools["random"]["in_training"] is False
    # Fixed rows: teams added to the file later must not change the panel.
    assert pools["hibiki20"]["rows"] == [0, 20] and pools["regmd_new"]["rows"] == [20, 520]
    assert len(load_teams_json(REGMD)[0]) >= 520


# --- Pools ----------------------------------------------------------------------------------

def test_rows_selects_a_slice_of_the_pool_file():
    teams = load_teams_json(REGMD)[0]
    got = build_panel_teams({"name": "x", "teams": str(REGMD), "rows": [0, 20]}, seed=5, pool_size=200)
    def key(t):
        return json.dumps(t, sort_keys=True)
    assert len(got) == 200 and {key(t) for t in got} == {key(t) for t in teams[:20]}


def test_pools_are_reproducible_and_their_fingerprint_follows_the_teams():
    entry = {"name": "random", "teams": "random"}
    a = teams_fingerprint(build_panel_teams(entry, seed=5, pool_size=16))
    assert a == teams_fingerprint(build_panel_teams(entry, seed=5, pool_size=16))
    assert a != teams_fingerprint(build_panel_teams(entry, seed=6, pool_size=16))


# --- Scores ---------------------------------------------------------------------------------

def test_average_weighs_opponents_equally_and_combines_their_intervals():
    mean, ci = average([_result(0.60, 0.03), _result(0.40, 0.04)])
    assert mean == pytest.approx(0.50)
    assert ci == pytest.approx(math.hypot(0.03, 0.04) / 2)


def test_change_counts_only_opponents_both_have_played():
    # The candidate also played the reference itself, and the reference played one the candidate did
    # not; counting either would compare different sets of opponents.
    cand = {"003": _result(0.55, 0.03), "006": _result(0.45, 0.03), "008": _result(0.10, 0.03)}
    ref = {"003": _result(0.50, 0.04), "006": _result(0.60, 0.04), "009": _result(0.90, 0.04)}
    delta, ci, shared = change(cand, ref)
    assert shared == ["003", "006"]
    assert delta == pytest.approx(-0.05)
    assert ci == pytest.approx(math.sqrt(2 * 0.03**2 + 2 * 0.04**2) / 2)


def test_change_without_shared_opponents_is_undefined():
    assert change({"003": _result(0.5, 0.03)}, {"004": _result(0.5, 0.03)}) is None


# --- Matches --------------------------------------------------------------------------------

def test_everyone_gets_the_same_matchups_against_an_opponent():
    state = match_rng(5, "random", "004").getstate()
    assert match_rng(5, "random", "004").getstate() == state
    assert match_rng(5, "random", "006").getstate() != state  # opponents' intervals stay independent
    assert match_rng(5, "vgc", "004").getstate() != state


@pytest.fixture
def played(monkeypatch):
    """Counts the matches really played, by wrapping `play_match`."""
    calls = []
    real = panel_mod.play_match

    def spy(*args, **kwargs):
        calls.append(args[1] if isinstance(args[1], str) else "checkpoint")
        return real(*args, **kwargs)

    monkeypatch.setattr(panel_mod, "play_match", spy)
    return calls


def _play_cand_vs_bot(tmp_path, pool="random"):
    """One match, from a new runner as a new process would have."""
    runner = PanelRunner(load_panel(tmp_path / "panel.json"), tmp_path / "out", "cpu", envs=4, threads=2)
    return runner.match(runner.entrant(tmp_path / "cand" / "latest.pt"), runner.panel.baselines[0], pool)


def test_a_saved_match_is_reused(tmp_path, played):
    _write_panel(tmp_path)
    _save_tiny_agent(tmp_path / "cand" / "latest.pt", seed=7)
    first = _play_cand_vs_bot(tmp_path)
    assert first["battles"] == 4 and played == ["simple_heuristics"]
    assert _play_cand_vs_bot(tmp_path) == first and len(played) == 1


def test_a_saved_match_is_not_reused_for_other_weights_teams_or_settings(tmp_path, played):
    _write_panel(tmp_path)
    _save_tiny_agent(tmp_path / "cand" / "latest.pt", seed=7)
    _play_cand_vs_bot(tmp_path)
    _save_tiny_agent(tmp_path / "cand" / "latest.pt", seed=8)  # a training run saved over latest.pt
    _play_cand_vs_bot(tmp_path)
    assert len(played) == 2
    _play_cand_vs_bot(tmp_path, pool="first20")
    assert len(played) == 3
    _write_panel(tmp_path, battles=2)
    _play_cand_vs_bot(tmp_path)
    assert len(played) == 4
    _write_panel(tmp_path, battles=2, pool_size=30)  # same pool name, other teams
    _play_cand_vs_bot(tmp_path)
    assert len(played) == 5


def test_pools_keep_separate_logs_so_they_can_run_in_parallel(tmp_path):
    runner = PanelRunner(load_panel(_write_panel(tmp_path)), tmp_path / "out", "cpu", envs=4, threads=2)
    runner.row("old", "random")
    runner.row("old", "first20")
    logs = {p.name: len(p.read_text(encoding="utf-8").splitlines()) for p in (tmp_path / "out").glob("*.jsonl")}
    assert logs == {"matches-random.jsonl": 2, "matches-first20.jsonl": 2}


def test_fresh_replays_saved_matches(tmp_path, played):
    panel = load_panel(_write_panel(tmp_path))
    PanelRunner(panel, tmp_path / "out", "cpu", envs=4, threads=2).row("old", "random")
    PanelRunner(panel, tmp_path / "out", "cpu", envs=4, threads=2, fresh=True).row("old", "random")
    assert len(played) == 4


def test_a_checkpoint_overwritten_during_the_run_is_refused(tmp_path):
    runner = PanelRunner(load_panel(_write_panel(tmp_path)), tmp_path / "out", "cpu", envs=4, threads=2)
    cand = _save_tiny_agent(tmp_path / "runs" / "cand" / "latest.pt", seed=7)
    runner.entrant(cand)  # identified, then training saves over it before it's loaded
    _save_tiny_agent(cand, seed=8)
    with pytest.raises(RuntimeError, match="changed during the evaluation"):
        runner.row(cand, "random")


def test_a_member_does_not_play_itself(tmp_path, played):
    runner = PanelRunner(load_panel(_write_panel(tmp_path)), tmp_path / "out", "cpu", envs=4, threads=2)
    copy = tmp_path / "elsewhere.pt"  # recognised by content, not by path
    copy.write_bytes((tmp_path / "runs" / "new" / "latest.pt").read_bytes())
    assert set(runner.row(copy, "random")) == {"old", "simple_heuristics"}


# --- The command ----------------------------------------------------------------------------

def _main(tmp_path, *extra):
    cand = tmp_path / "runs" / "cand" / "latest.pt"
    if not cand.is_file():
        _save_tiny_agent(cand, seed=7)
    return main([str(cand), "--panel", str(tmp_path / "panel.json"), "--out", str(tmp_path / "out"),
                 "--device", "cpu", "--envs", "4", "--threads", "2", *extra])


def test_command_prints_and_saves_the_report(tmp_path, capsys):
    _write_panel(tmp_path)
    assert _main(tmp_path) == 0
    text = capsys.readouterr().out
    assert "random" in text and "first20" in text and "simple_heuristics" in text and "vs new" in text

    report = json.loads(next((tmp_path / "out").glob("cand-*.json")).read_text(encoding="utf-8"))
    assert set(report["pools"]) == {"random", "first20"}
    pool = report["pools"]["random"]
    assert set(pool["opponents"]) == {"old", "new", "simple_heuristics"}
    assert set(pool["changes"]["new"]) == {"panel", "simple_heuristics"}
    assert pool["changes"]["new"]["panel"]["opponents"] == ["old"]
    assert report["engine_commit"] and report["checkpoint_sha256"]


def test_drop_check_sets_the_exit_code(tmp_path, capsys):
    _write_panel(tmp_path)
    assert _main(tmp_path, "--pools", "random", "--max-drop", "100") == 0
    assert "FAIL" not in capsys.readouterr().out
    assert _main(tmp_path, "--pools", "random", "--max-drop", "-100") == 1  # every change is a "drop"
    out = capsys.readouterr().out
    assert "FAIL" in out and "random" in out


def test_compare_to_takes_a_checkpoint_path(tmp_path, capsys):
    _write_panel(tmp_path)
    teacher = _save_tiny_agent(tmp_path / "runs" / "teacher" / "latest.pt", seed=11)
    assert _main(tmp_path, "--pools", "random", "--compare-to", str(teacher)) == 0
    assert "vs teacher" in capsys.readouterr().out


def test_unknown_pool_is_an_error(tmp_path):
    _write_panel(tmp_path)
    with pytest.raises(SystemExit) as e:
        _main(tmp_path, "--pools", "nope")
    assert e.value.code == 2
