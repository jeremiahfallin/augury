"""Regression tests for Showdown bridge/bench, server scripts, and upgrade_engine.py."""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ppokemon_rl.showdown import merge_showdown_worker_outputs, summarize_showdown_results

PROJECT_DIR = Path(__file__).resolve().parent.parent


def test_summarize_showdown_results_zero_counted_is_strict_json():
    s = summarize_showdown_results([])
    assert s["counted"] == 0
    assert s["win_rate"] is None
    assert s["ci95"] is None
    dumped = json.dumps(s, allow_nan=False)
    assert json.loads(dumped)["win_rate"] is None

    s_desync = summarize_showdown_results([{"battle": "b1", "won": False, "failure": "desync"}])
    assert s_desync["counted"] == 0
    assert s_desync["desyncs"] == 1
    assert s_desync["win_rate"] is None
    json.dumps(s_desync, allow_nan=False)


def test_merge_showdown_worker_outputs_survives_truncated_jsonl_and_bad_summary(tmp_path: Path):
    w1 = tmp_path / "_workers" / "w1"
    w2 = tmp_path / "_workers" / "w2"
    w1.mkdir(parents=True)
    w2.mkdir(parents=True)
    good_row = {"battle": "b1", "won": True, "failure": None, "our_team_hash": "aa", "opp_team_hash": "bb"}
    (w1 / "battles.jsonl").write_text(json.dumps(good_row) + '\n{"battle": "b2", "trunc\n', encoding="utf-8")
    (w1 / "summary.json").write_text("{corrupt json", encoding="utf-8")
    good_row2 = {"battle": "b3", "won": False, "failure": None, "our_team_hash": "bb", "opp_team_hash": "aa"}
    (w2 / "battles.jsonl").write_text(json.dumps(good_row2) + "\n", encoding="utf-8")
    (w2 / "summary.json").write_text(json.dumps({
        "counted": 1, "wins": 0, "losses": 1, "ties": 0, "desyncs": 0,
        "poke_env_parse_errors": {"ours": 2},
    }), encoding="utf-8")

    merged = merge_showdown_worker_outputs(
        tmp_path,
        [w1, w2],
        [{"worker": 1, "rc": 1}, {"worker": 2, "rc": 0}],
        wall_s=5.0,
    )
    assert merged["counted"] == 2
    assert merged["wins"] == 1 and merged["losses"] == 1
    assert merged["pairs"] == 1
    assert merged["poke_env_parse_errors"] == {"ours": 2}
    json.dumps(merged, allow_nan=False)


def test_mirror_player_forfeits_on_teampreview_invalid_choice(tmp_path: Path):
    pytest.importorskip("poke_env")
    from ppokemon_rl.showdown_bench import MirrorPlayer

    player = object.__new__(MirrorPlayer)
    player.out = tmp_path
    player.mirrors = {}
    player.failures = {}
    player.sent = {}
    player._preview_sent = set()
    player._forfeit_sent = set()
    player._order = lambda _b: SimpleNamespace(message="/choose team 1234")

    battle = SimpleNamespace(battle_tag="battle-gen9championsvgc2026regmd-1")
    assert player.teampreview(battle) == "/choose team 1234"
    # Second duplicate teampreview call without failure stays suppressed
    assert player.teampreview(battle) == ""
    # Once marked failed (e.g., Showdown returned [Invalid choice]), teampreview MUST forfeit once
    player.failures[battle.battle_tag] = "Showdown refused choice"
    assert player.teampreview(battle) == "/forfeit"
    assert player.teampreview(battle) == ""


def test_wait_with_stall_guard_propagates_errors_and_forfeits_on_stall(tmp_path: Path):
    pytest.importorskip("poke_env")
    from ppokemon_rl.showdown_bench import _wait_with_stall_guard

    class FakeClient:
        def __init__(self, loop):
            self.loop = loop
            self.sent: list[tuple[str, str]] = []
            self.stopped = False

        async def send_message(self, msg: str, room: str = "") -> None:
            self.sent.append((room, msg))

        async def stop_listening(self) -> None:
            self.stopped = True

    async def _run_error():
        ours = SimpleNamespace(results=[], battles={}, failures={}, mirrors={}, ps_client=None)

        async def boom():
            raise RuntimeError("server connection refused")

        task = asyncio.create_task(boom())
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="server connection refused"):
            await _wait_with_stall_guard(task, ours, None, tmp_path, stall_seconds=5.0)

    asyncio.run(_run_error())

    async def _run_stall():
        loop = asyncio.get_running_loop()
        client = FakeClient(loop)
        open_battle = SimpleNamespace(turn=1, finished=False, last_request={"active": []})
        ours = SimpleNamespace(
            results=[],
            battles={"b-stall": open_battle},
            failures={},
            mirrors={},
            ps_client=client,
        )

        async def hang():
            await asyncio.sleep(60)

        task = asyncio.create_task(hang())
        await _wait_with_stall_guard(task, ours, None, tmp_path, stall_seconds=0.5)
        assert task.cancelled()
        assert ("b-stall", "/forfeit") in client.sent
        assert client.stopped is True
        assert list(tmp_path.glob("stall-*.json"))

    asyncio.run(_run_stall())


def test_wait_with_stall_guard_resets_when_turns_advance(tmp_path: Path):
    pytest.importorskip("poke_env")
    from ppokemon_rl.showdown_bench import _wait_with_stall_guard

    async def _run_active_long_game():
        open_battle = SimpleNamespace(turn=1, finished=False, last_request={"active": []})
        ours = SimpleNamespace(
            results=[],
            battles={"b-long": open_battle},
            failures={},
            mirrors={},
            ps_client=None,
        )

        async def slow_but_progressing():
            # Total duration (0.75s) exceeds stall_seconds (0.35s), but turns advance every 0.15s.
            for t in range(2, 7):
                await asyncio.sleep(0.15)
                open_battle.turn = t
            open_battle.finished = True
            ours.results.append({"battle": "b-long", "won": True, "tied": False, "turns": 6, "desync": False})

        task = asyncio.create_task(slow_but_progressing())
        await _wait_with_stall_guard(task, ours, None, tmp_path, stall_seconds=0.35)
        assert not task.cancelled()
        assert len(ours.results) == 1
        assert not list(tmp_path.glob("stall-*.json"))

    asyncio.run(_run_active_long_game())


def test_send_pair_pm_and_wait_ack_handles_ack_and_timeout():
    pytest.importorskip("poke_env")
    from ppokemon_rl.showdown_bench import _send_pair_pm_and_wait_ack

    async def _run():
        loop = asyncio.get_running_loop()

        class FakeClient:
            def __init__(self, reply: str | None):
                self.loop = loop
                self.reply = reply
                self.sent: list[str] = []

            async def _handle_message(self, _message: str):
                pass

            async def send_message(self, msg: str, _room: str = "") -> None:
                self.sent.append(msg)
                if self.reply is not None:
                    await self._handle_message(self.reply)

        ps_ok = FakeClient("|pm| hibiki1| ppkagent123|ppk-pair-ack 42")
        ours_ok = SimpleNamespace(ps_client=ps_ok)
        assert await _send_pair_pm_and_wait_ack(ours_ok, "hibiki1", "ppk-pair 42", "ppk-pair-ack 42", timeout=1.0) is True
        assert ps_ok.sent == ["/pm hibiki1, ppk-pair 42"]

        ps_to = FakeClient(None)
        ours_to = SimpleNamespace(ps_client=ps_to)
        assert await _send_pair_pm_and_wait_ack(ours_to, "hibiki1", "ppk-pair 42", "ppk-pair-ack 42", timeout=0.05) is False

    asyncio.run(_run())


def test_build_paired_showdown_teams_recognizes_limitless(monkeypatch, tmp_path: Path):
    pytest.importorskip("poke_env")
    import random

    from ppokemon_rl import showdown_bench as sb

    fake_pool = tmp_path / "limitless.json"
    team = [{"species": "Pikachu", "moves": ["Fake Out"], "level": 50}]
    fake_pool.write_text(json.dumps({"teams": [team, team]}), encoding="utf-8")
    monkeypatch.setattr(sb, "LIMITLESS_REGMD_POOL_PATH", fake_pool)
    ours, opp, uses_json = sb._build_paired_showdown_teams("limitless", 4, 7, random.Random(1), None)
    assert uses_json is True
    assert len(ours) == 4 and len(opp) == 4


def test_foulplay_team_dicts_to_export_handles_none_ivs():
    fp_src = PROJECT_DIR / "server" / "foulplay" / "run_bo1.py"
    tree = ast.parse(fp_src.read_text(encoding="utf-8"))
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "team_dicts_to_export")
    ns: dict = {
        "STAT_LABELS": (("hp", "HP"), ("atk", "Atk"), ("def", "Def"), ("spa", "SpA"), ("spd", "SpD"), ("spe", "Spe"))
    }
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(fp_src), "exec"), ns)
    out = ns["team_dicts_to_export"]([
        {
            "species": "Indeedee-F",
            "item": "Psychic Seed",
            "ability": "Psychic Surge",
            "level": 50,
            "evs": {"hp": 32, "def": 32, "spd": 2},
            "ivs": {"hp": None, "atk": 31, "spe": 0},
            "moves": ["Follow Me", "Trick Room"],
        }
    ])
    assert "None" not in out
    assert "IVs: 0 Spe" in out


def test_upgrade_engine_rollback_and_status(tmp_path: Path, monkeypatch, capsys):
    # Import root upgrade_engine.py without mutating ../ppokemon-engine
    import importlib.util

    spec = importlib.util.spec_from_file_location("upgrade_engine_mod", PROJECT_DIR / "upgrade_engine.py")
    assert spec is not None and spec.loader is not None
    ue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ue)

    work = tmp_path / "work"
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    subprocess.run(["git", "-C", str(work), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(work), "config", "user.name", "Test"], check=True)
    (work / "SHOWDOWN_PIN").write_text("aaa111\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(work), "add", "SHOWDOWN_PIN"], check=True)
    subprocess.run(["git", "-C", str(work), "commit", "-q", "-m", "c1"], check=True)
    c1 = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(["git", "-C", str(work), "update-ref", "refs/remotes/origin/rl-stable", c1], check=True)

    (work / "SHOWDOWN_PIN").write_text("bbb222\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(work), "add", "SHOWDOWN_PIN"], check=True)
    subprocess.run(["git", "-C", str(work), "commit", "-q", "-m", "c2"], check=True)
    c2 = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(["git", "-C", str(work), "update-ref", "refs/remotes/origin/agent-accepted", c2], check=True)

    # Checkout c1 detached
    subprocess.run(["git", "-C", str(work), "checkout", "-q", "--detach", c1], check=True)
    monkeypatch.setattr(ue, "ENGINE", work)

    orig_run = subprocess.run

    def _run_no_fetch(cmd, *a, **kw):
        if len(cmd) >= 4 and cmd[0] == "git" and cmd[3] == "fetch":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return orig_run(cmd, *a, **kw)

    # 1. --status shows up to date for rl-stable and 1 newer for latest accepted
    monkeypatch.setattr(ue.subprocess, "run", _run_no_fetch)
    monkeypatch.setattr(sys, "argv", ["upgrade_engine.py", "--status"])
    ue.main()
    out = capsys.readouterr().out
    assert "up to date" in out
    assert "1 commit(s) newer" in out

    # 2. Failed uv sync rolls HEAD back to c1 (and passes --inexact to preserve optional groups)
    sync_cmds: list[list[str]] = []

    def fake_run_sync_fail(cmd, *a, **kw):
        if cmd[:2] == ["uv", "sync"]:
            sync_cmds.append(list(cmd))
            return SimpleNamespace(returncode=1)
        return _run_no_fetch(cmd, *a, **kw)

    monkeypatch.setattr(ue.subprocess, "run", fake_run_sync_fail)
    monkeypatch.setattr(sys, "argv", ["upgrade_engine.py", "--latest"])
    with pytest.raises(SystemExit, match="Rolled engine checkout back"):
        ue.main()
    assert len(sync_cmds) == 1 and "--inexact" in sync_cmds[0]
    head_after = orig_run(["git", "-C", str(work), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert head_after == c1

    # 3. Failed post-rebuild validation rolls HEAD back to c1 AND re-syncs previous bindings with --inexact
    val_sync_cmds: list[list[str]] = []

    def fake_run_ok(cmd, *a, **kw):
        if cmd[:2] == ["uv", "sync"]:
            val_sync_cmds.append(list(cmd))
            return SimpleNamespace(returncode=0)
        return _run_no_fetch(cmd, *a, **kw)

    monkeypatch.setattr(ue.subprocess, "run", fake_run_ok)
    monkeypatch.setattr(ue, "validate_bindings", lambda: (False, "OBSERVATION_LEN mismatch"))
    monkeypatch.setattr(sys, "argv", ["upgrade_engine.py", "--latest"])
    with pytest.raises(SystemExit, match="Rolled engine checkout back"):
        ue.main()
    assert len(val_sync_cmds) == 2  # initial rebuild + restore sync after rollback
    assert all("--inexact" in c for c in val_sync_cmds)
    head_after_val = orig_run(["git", "-C", str(work), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert head_after_val == c1

    # 4. Successful rebuild + validation warns on SHOWDOWN_PIN change and moves HEAD to c2
    monkeypatch.setattr(ue, "validate_bindings", lambda: (True, ""))
    monkeypatch.setattr(sys, "argv", ["upgrade_engine.py", "--latest"])
    ue.main()
    out2 = capsys.readouterr().out
    assert "WARNING: SHOWDOWN_PIN changed" in out2
    head_final = orig_run(["git", "-C", str(work), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert head_final == c2

    # 5. --status at c2 reports checkout is 1 commit ahead of rl-stable
    monkeypatch.setattr(sys, "argv", ["upgrade_engine.py", "--status"])
    ue.main()
    out3 = capsys.readouterr().out
    assert "checkout is 1 commit(s) ahead" in out3


def test_server_scripts_preserve_tower_cpu_pinning_and_safety():
    setup_sh = (PROJECT_DIR / "server" / "setup.sh").read_text(encoding="utf-8")
    assert "--cpuset-cpus=0-9,12-19" in setup_sh
    assert "origin/rl-stable" in setup_sh

    showdown_sh = (PROJECT_DIR / "server" / "showdown.sh").read_text(encoding="utf-8")
    # Every docker run in showdown.sh must pin CPUs off 10-11
    for line in showdown_sh.splitlines():
        if "docker run " in line:
            assert "--cpuset-cpus=0-9,12-19" in line, f"Missing CPU pin on: {line}"
    assert "showdown.tmp" in showdown_sh
    assert ".ppk-stamp" in showdown_sh
    assert "image_id()" in showdown_sh
    assert "as_user()" not in showdown_sh

    run_sh = (PROJECT_DIR / "server" / "run.sh").read_text(encoding="utf-8")
    assert "--cpuset-cpus=0-9,12-19" in run_sh
    assert "--init" in run_sh
    assert "--shm-size=1g" in run_sh

    dash_sh = (PROJECT_DIR / "server" / "dashboard.sh").read_text(encoding="utf-8")
    assert "/health" in dash_sh
    assert "2>&1 >&2" not in dash_sh

    hibiki_sh = (PROJECT_DIR / "server" / "hibiki.sh").read_text(encoding="utf-8")
    assert "docker run --rm --gpus all --cpuset-cpus=0-9,12-19" in hibiki_sh
    assert "torch.version.cuda is not None and torch.cuda.is_available()" in hibiki_sh
    assert '"$n" -lt 1' in hibiki_sh

    fp_sh = (PROJECT_DIR / "server" / "foulplay.sh").read_text(encoding="utf-8")
    assert "--cpuset-cpus=0-9,12-19" in fp_sh
    assert "$TEAMS:/teams/teams_meta.json:ro" in fp_sh
    assert "$ROOT/ppokemon-rl/pools:/pools:ro" in fp_sh
    assert "$ROOT/ppokemon-rl/runs:/runs:ro" in fp_sh

    fp_df = (PROJECT_DIR / "server" / "foulplay" / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim-bookworm" in fp_df
