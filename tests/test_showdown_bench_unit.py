"""Focused unit tests for `showdown_bench.py` helpers and `dashboard.py` CLI parsing."""

from __future__ import annotations

import asyncio
import io
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from poke_env.teambuilder import Teambuilder

from ppokemon_rl import dashboard
from ppokemon_rl import showdown_bench as sb


class _StaticTeambuilder(Teambuilder):
    def __init__(self, team: str):
        self.team = team
        self.calls = 0

    def yield_team(self) -> str:
        self.calls += 1
        return self.team


def test_queued_teams_order_fallback_and_repeat_last():
    fb = _StaticTeambuilder("fallback-team")
    q = sb.QueuedTeams(["team-a", "team-b"], fallback=fb)
    assert q.yield_team() == "team-a"
    assert q.yield_team() == "team-b"
    assert q.yield_team() == "fallback-team"
    assert fb.calls == 1

    q_no_fb = sb.QueuedTeams(["team-1", "team-2"])
    assert q_no_fb.yield_team() == "team-1"
    assert q_no_fb.yield_team() == "team-2"
    assert q_no_fb.yield_team() == "team-2"


def test_pool_teams_skips_validator_refused_entries(monkeypatch):
    bad_team = [{"species": "Greninja", "ability": "Battle Bond", "moves": ["Surf"], "level": 50}]
    good_team = [{"species": "Pikachu", "ability": "Static", "moves": ["Fake Out"], "level": 50}]

    class FakePool:
        def __init__(self, teams):
            self._teams = teams

        def __len__(self):
            return len(self._teams)

        def team(self, idx: int):
            return self._teams[idx]

    class SeqRng:
        def __init__(self, seq):
            self._seq = list(seq)

        def randrange(self, _n: int) -> int:
            return self._seq.pop(0)

    monkeypatch.setattr(sb, "validator_refuses", lambda t: t[0]["species"] == "Greninja")
    pt = sb.PoolTeams(SeqRng([0, 0, 1]), team_pool=FakePool([bad_team, good_team]))
    packed = pt.yield_team()
    assert packed.startswith("Pikachu|")


def test_choice_order_message():
    order = sb.ChoiceOrder("move 1 +2, switch 3")
    assert order.choice == "move 1 +2, switch 3"
    assert order.message == "/choose move 1 +2, switch 3"


def test_tolerant_parsing_skips_bad_line_and_delivers_remaining():
    class BaseHandler:
        def __init__(self):
            self.seen: list[list[str]] = []
            self.logger = SimpleNamespace(debug=lambda *_a, **_kw: None)

        async def _handle_battle_message(self, split_messages: list[list[str]]):
            parts = split_messages[1]
            if len(parts) > 1 and parts[1] == "badline":
                raise KeyError("round")
            self.seen.append(parts)

    class TolerantSub(sb.TolerantParsing, BaseHandler):
        pass

    inst = TolerantSub()
    payload = [
        [">battle-regmd-1"],
        ["", "turn", "1"],
        ["", "badline", "unexpected"],
        ["", "win", "ppkagent"],
    ]
    asyncio.run(inst._handle_battle_message(payload))
    assert inst.parse_errors == 1
    assert inst.seen == [["", "turn", "1"], ["", "win", "ppkagent"]]


def test_random_decider_is_reproducible():
    choices = ["move 1 +1, move 1 +2", "switch 3, protect", "move 2 -2, switch 4"]
    d1 = sb.random_decider(random.Random(99))
    d2 = sb.random_decider(random.Random(99))
    seq1 = [d1(None, 0, choices) for _ in range(10)]  # type: ignore[arg-type]
    seq2 = [d2(None, 0, choices) for _ in range(10)]  # type: ignore[arg-type]
    assert seq1 == seq2
    assert all(c in choices for c in seq1)


def test_dump_stall_records_only_unfinished_battles(tmp_path: Path):
    fake_env = SimpleNamespace(
        observation=lambda s: {"request": {"type": "move", "side": s}},
    )
    ours = SimpleNamespace(
        battles={
            "b-done": SimpleNamespace(turn=7, finished=True, last_request={"wait": True}),
            "b-open": SimpleNamespace(turn=3, finished=False, last_request={"active": [{"moves": []}]}),
            "b-unmirrored": SimpleNamespace(turn=1, finished=False, last_request={"teamPreview": True}),
        },
        failures={"b-unmirrored": "no mirror"},
        mirrors={"b-open": SimpleNamespace(env=fake_env)},
    )
    them = SimpleNamespace(
        battles={
            "b-open": SimpleNamespace(last_request={"active": [{"moves": [{"id": "protect"}]}]}),
        }
    )
    out_path = sb.dump_stall(ours, them, tmp_path)  # type: ignore[arg-type]
    assert out_path.is_file()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    by_tag = {row["battle"]: row for row in data}
    assert set(by_tag) == {"b-open", "b-unmirrored"}
    assert by_tag["b-open"]["mirrored"] is True
    assert by_tag["b-open"]["engine_requests"] == [
        {"type": "move", "side": 0},
        {"type": "move", "side": 1},
    ]
    assert by_tag["b-open"]["their_request"] == {"active": [{"moves": [{"id": "protect"}]}]}
    assert by_tag["b-unmirrored"]["mirrored"] is False
    assert by_tag["b-unmirrored"]["failure"] == "no mirror"
    assert by_tag["b-unmirrored"]["engine_requests"] is None


def test_fmt_win_rate_formats_none_and_numbers():
    assert sb._fmt_win_rate({"win_rate": None, "ci95": None}) == "n/a"
    assert sb._fmt_win_rate({"win_rate": 0.625, "ci95": None}) == "62.5%"
    assert sb._fmt_win_rate({"win_rate": 0.55, "ci95": 0.031}) == "55.0% +/- 3.1%"


def test_run_parallel_showdown_shards_merges_and_exits_nonzero_on_worker_failure(monkeypatch, tmp_path: Path):
    launched_cmds: list[list[str]] = []

    def make_fake_popen(rcs_by_worker: dict[int, int]):
        def _fake_popen(cmd, **_kwargs):
            launched_cmds.append(list(cmd))
            out_dir = Path(cmd[cmd.index("--out") + 1])
            w_idx = int(out_dir.name.lstrip("w"))
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "config.json").write_text(
                json.dumps({"checkpoint": "random", "teams": "meta"}), encoding="utf-8"
            )
            rows = [
                {"battle": f"b{w_idx}-1", "won": True, "failure": None, "our_team_hash": f"a{w_idx}", "opp_team_hash": f"b{w_idx}"},
                {"battle": f"b{w_idx}-2", "won": False, "failure": None, "our_team_hash": f"b{w_idx}", "opp_team_hash": f"a{w_idx}"},
            ]
            (out_dir / "battles.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            (out_dir / "summary.json").write_text(
                json.dumps({"counted": 2, "wins": 1, "losses": 1, "ties": 0, "desyncs": 0, "seconds": 1.0}),
                encoding="utf-8",
            )
            rc = rcs_by_worker[w_idx]
            return SimpleNamespace(
                stdout=io.StringIO(f"worker {w_idx} done\n"),
                wait=lambda timeout=None: rc,
                terminate=lambda: None,
                kill=lambda: None,
            )

        return _fake_popen

    args = SimpleNamespace(
        checkpoint="random",
        opponent="heuristic",
        teams="meta",
        paired=True,
        seed=100,
        server="ws://localhost:8018/showdown/websocket",
        username="ppktest",
        search=True,
        search_threads=0,
    )

    # 1. Both workers succeed -> merged summary.json written, no SystemExit
    out_ok = tmp_path / "ok"
    monkeypatch.setattr(sb.subprocess, "Popen", make_fake_popen({1: 0, 2: 0}))
    sb._run_parallel_showdown(
        args,
        ["hibiki1", "hibiki2"],
        [2, 2],
        "hibikix2",
        out_ok,
        [
            "random", "--challenge", "hibiki", "--battles", "4", "--search",
            "--search-depth2-children", "1", "--seed", "100",
        ],
    )
    summary = json.loads((out_ok / "summary.json").read_text(encoding="utf-8"))
    assert summary["counted"] == 4 and summary["wins"] == 2 and summary["losses"] == 2
    assert summary["pairs"] == 2
    assert len(launched_cmds) == 2
    assert "--challenge" in launched_cmds[0] and "hibiki1" in launched_cmds[0]
    assert "--username" in launched_cmds[1] and "ppktestw2" in launched_cmds[1]
    assert "--search-threads" in launched_cmds[0] and "8" in launched_cmds[0]
    for cmd in launched_cmds:
        idx = cmd.index("--search-depth2-children")
        assert cmd[idx + 1] == "1"

    # 2. One worker exits nonzero -> still writes merged summary.json, then exits 1
    out_fail = tmp_path / "fail"
    monkeypatch.setattr(sb.subprocess, "Popen", make_fake_popen({1: 0, 2: 1}))
    with pytest.raises(SystemExit) as exc:
        sb._run_parallel_showdown(
            args,
            ["hibiki1", "hibiki2"],
            [2, 2],
            "hibikix2",
            out_fail,
            ["random", "--challenge", "hibiki", "--battles", "4", "--search"],
        )
    assert exc.value.code == 1
    assert (out_fail / "summary.json").is_file()


def test_dashboard_main_parses_cli_args_and_closes_server(monkeypatch, tmp_path: Path):
    captured: dict = {}

    class FakeServer:
        def __init__(self):
            self.closed = False

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            self.closed = True

    fake_server = FakeServer()

    def fake_create_server(runs_dir: Path, host: str, port: int):
        captured["runs_dir"] = runs_dir
        captured["host"] = host
        captured["port"] = port
        return fake_server

    monkeypatch.setattr(dashboard, "create_server", fake_create_server)
    monkeypatch.setattr(
        sys, "argv", ["ppk-dash", "--host", "0.0.0.0", "--port", "9012", "--runs", str(tmp_path)]
    )
    dashboard.main()
    assert captured == {"runs_dir": tmp_path, "host": "0.0.0.0", "port": 9012}
    assert fake_server.closed is True
