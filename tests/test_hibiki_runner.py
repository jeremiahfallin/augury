"""Fast unit tests for `server/hibiki/run_bo1.py` (no live Hibiki/Showdown process required)."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

from ppokemon_rl.showdown import paired_team_index as showdown_paired_team_index

PROJECT_DIR = Path(__file__).resolve().parent.parent
HIBIKI_RUNNER = PROJECT_DIR / "server" / "hibiki" / "run_bo1.py"


def _load_hibiki_module():
    spec = importlib.util.spec_from_file_location("hibiki_run_bo1_test_mod", HIBIKI_RUNNER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hibiki_paired_team_index_matches_showdown():
    mod = _load_hibiki_module()
    weights = [3.2, 2.5, 1.8, 1.0, 0.7]
    for seed in (1, 42, 2026):
        for pair_idx in range(20):
            for slot in (0, 1):
                assert mod.paired_team_index(seed, pair_idx, slot, weights) == showdown_paired_team_index(
                    seed, pair_idx, slot, weights
                )


def test_hibiki_normalize_set_load_pool_and_export_ppk_pool(tmp_path: Path):
    mod = _load_hibiki_module()

    normed = mod._normalize_set({
        "species": "Indeedee-F",
        "item": "Psychic Seed",
        "ability": "Psychic Surge",
        "moves": ["Follow Me", "Trick Room"],
        "evs": {"hp": 32, "def": 32, "spd": 2},
        "ivs": {"hp": None, "atk": 0},
    })
    assert normed["name"] == "Indeedee-F"
    assert normed["level"] == 50
    assert normed["evs"] == {"hp": 32, "atk": 0, "def": 32, "spa": 0, "spd": 2, "spe": 0}
    assert normed["ivs"] == {"hp": 31, "atk": 0, "def": 31, "spa": 31, "spd": 31, "spe": 31}

    # 1. Load ppokemon set-dict pool format
    ppk_pool = tmp_path / "ppk_pool.json"
    ppk_pool.write_text(json.dumps({
        "archetypes": [{"label": "sun", "weight": 2.5}, {"label": "rain", "weight": 1.5}],
        "teams": [
            [{"species": "Torkoal", "moves": ["Eruption"]}],
            [{"species": "Pelipper", "moves": ["Hurricane"]}],
        ],
    }), encoding="utf-8")
    parsed, weights = mod.load_team_pool(ppk_pool, parse_paste=lambda _s: [])
    assert [lbl for _, lbl in parsed] == ["sun", "rain"]
    assert weights == [2.5, 1.5]
    assert parsed[0][0][0]["species"] == "Torkoal"

    # 2. Load openVGCengine paste bucket format + export_ppk_pool
    bucket_path = tmp_path / "bucket.json"
    bucket_path.write_text(json.dumps({
        "teams": [
            {"label": "team_alpha", "src": "PASTE_A", "weight": 3.0},
            {"label": "team_beta", "src": "PASTE_B", "weight": 1.0},
        ]
    }), encoding="utf-8")

    def fake_parse_paste(src: str):
        sp = "Incineroar" if src == "PASTE_A" else "Rillaboom"
        return [{"species": sp, "moves": ["Fake Out"], "ivs": {"spe": None}}]

    exported_path = tmp_path / "out" / "exported.json"
    mod.export_ppk_pool(bucket_path, exported_path, fake_parse_paste)
    exported = json.loads(exported_path.read_text(encoding="utf-8"))
    assert exported["archetypes"] == [
        {"label": "team_alpha", "weight": 3.0},
        {"label": "team_beta", "weight": 1.0},
    ]
    assert exported["teams"][0][0]["species"] == "Incineroar"
    assert exported["teams"][0][0]["ivs"]["spe"] == 31

    # 3. Empty / invalid pool raises ValueError
    empty_path = tmp_path / "empty.json"
    empty_path.write_text(json.dumps({"teams": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="empty team pool"):
        mod.load_team_pool(empty_path, fake_parse_paste)


def test_hibiki_main_async_pair_step_timeout_leave_and_ties(tmp_path: Path, monkeypatch, capsys):
    mod = _load_hibiki_module()

    # Keep sys.path clean after the test
    monkeypatch.setattr(sys, "path", list(sys.path))

    # Build minimal fake openVGCengine directory & team pool
    root = tmp_path / "hibiki_root"
    (root / "models").mkdir(parents=True)
    (root / "models" / "ckpt_61000.pt").write_bytes(b"stub")
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps({
        "archetypes": [
            {"label": "T0", "weight": 1.0},
            {"label": "T1", "weight": 1.0},
            {"label": "T2", "weight": 1.0},
        ],
        "teams": [
            [{"species": "Torkoal", "moves": ["Protect"]}],
            [{"species": "Pelipper", "moves": ["Protect"]}],
            [{"species": "Incineroar", "moves": ["Protect"]}],
        ],
    }), encoding="utf-8")

    # Install lightweight stub `vgc_trainer.*` modules for `main_async`
    events_log: dict = {"sent": [], "left": [], "teams_sent": []}

    class FakeBattle:
        def __init__(self, tag: str, result=None, hang: bool = False):
            self.tag = tag
            self.ots = True
            self._preview_waits = 0
            loop = asyncio.get_running_loop()
            self.done = loop.create_future()
            if not hang and result is not None:
                self.done.set_result(result)

    class FakeBaseClient:
        def __init__(self, uri, username, agent, team, fmt="", formats=None):
            self.uri = uri
            self.username = username
            self.agent = agent
            self.team = team
            self.fmt = fmt
            self.formats = formats or []
            self.closed_sheet_search = False
            self.challenges: asyncio.Queue = asyncio.Queue()
            self.new_battle: asyncio.Queue = asyncio.Queue()
            self.ws = types.SimpleNamespace(closed=False, state="OPEN")
            self._accept_count = 0

        async def connect(self):
            # Arm pair seed 42 via PM, then enqueue challenge #1
            await self.on_server_line(["", "pm", " ppkagent", f" {self.username}", "ppk-pair 42"])
            await self.challenges.put(("ppkagent", "gen9championsvgc2026regmd"))

        async def on_server_line(self, parts: list[str]):
            return None

        async def send(self, msg: str):
            events_log["sent"].append(msg)
            if msg.startswith("|/utm "):
                events_log["teams_sent"].append(msg[len("|/utm "):])
            elif msg.startswith("|/accept "):
                self._accept_count += 1
                if self._accept_count == 1:
                    # Simulate challenge expiring / battle never starting; queue challenge #2 for next loop iteration
                    await self.challenges.put(("ppkagent", "gen9championsvgc2026regmd"))
                    return
                elif self._accept_count == 2:
                    await self.new_battle.put(FakeBattle("b-timeout", hang=True))
                elif self._accept_count == 3:
                    res = types.SimpleNamespace(winner="", turns=6, errors=[])
                    await self.new_battle.put(FakeBattle("b-tie", result=res))
                elif self._accept_count == 4:
                    res = types.SimpleNamespace(winner="hibiki1", turns=5, errors=[])
                    await self.new_battle.put(FakeBattle("b-win", result=res))

        async def leave(self, battle):
            events_log["left"].append(battle.tag)
            if self._accept_count < 4:
                await self.challenges.put(("ppkagent", "gen9championsvgc2026regmd"))

    class FakeAgent:
        def __init__(self, *_a, **_kw):
            pass

        def use_value_brings(self, _v):
            return False

    vgc_trainer = types.ModuleType("vgc_trainer")
    vgc_trainer.gpu_lock = types.SimpleNamespace(configure=lambda _d: None)
    vgc_showdown = types.ModuleType("vgc_trainer.showdown")
    vgc_showdown.belief = types.SimpleNamespace(DEX=tmp_path / "no_dex", PRIORS=tmp_path)
    vgc_agent = types.ModuleType("vgc_trainer.showdown.agent")
    vgc_agent.Agent = FakeAgent
    vgc_battle = types.ModuleType("vgc_trainer.showdown.battle")
    vgc_battle.BaseClient = FakeBaseClient
    vgc_ls = types.ModuleType("vgc_trainer.showdown.live_search")
    vgc_ls.SEARCH_ARMS = {"S256n": "arm"}
    vgc_ls.LiveSearch = object
    vgc_teams = types.ModuleType("vgc_trainer.showdown.teams")
    vgc_teams.pack = lambda sets: sets[0]["species"]
    vgc_teams.parse_paste = lambda _s: []
    vgc_tracker = types.ModuleType("vgc_trainer.showdown.tracker")
    vgc_tracker.to_id = lambda s: re.sub(r"[^a-z0-9]+", "", str(s or "").lower())

    for name, mod_obj in (
        ("vgc_trainer", vgc_trainer),
        ("vgc_trainer.showdown", vgc_showdown),
        ("vgc_trainer.showdown.agent", vgc_agent),
        ("vgc_trainer.showdown.battle", vgc_battle),
        ("vgc_trainer.showdown.live_search", vgc_ls),
        ("vgc_trainer.showdown.teams", vgc_teams),
        ("vgc_trainer.showdown.tracker", vgc_tracker),
    ):
        monkeypatch.setitem(sys.modules, name, mod_obj)

    # Speed up 30s startup timeout and 1s error sleep for instant test execution
    orig_wait_for = asyncio.wait_for
    orig_sleep = asyncio.sleep

    async def fast_wait_for(coro, timeout):
        return await orig_wait_for(coro, min(timeout, 0.05))

    async def fast_sleep(delay):
        await orig_sleep(min(delay, 0.01))

    monkeypatch.setattr(mod.asyncio, "wait_for", fast_wait_for)
    monkeypatch.setattr(mod.asyncio, "sleep", fast_sleep)

    args = argparse.Namespace(
        openvgc_root=str(root),
        websocket_uri="ws://localhost:8018/showdown/websocket",
        ps_username="hibiki1",
        formats="gen9championsvgc2026regmd",
        checkpoint="",
        reply_policy="",
        preview_head="",
        device="cpu",
        ots=False,
        search="off",
        search_arm="S256n",
        lead_arm="v3",
        cand_temp=2.0,
        value_bring=0.0,
        temperature=1.0,
        min_p=0.05,
        closer=0.0,
        search_deadline=0.0,
        team_pool=str(pool_path),
        export_ppk_pool="",
        paired=True,
        seed=1,
        run_count=4,
        battle_timeout=0.05,
        log_level="WARNING",
    )
    asyncio.run(mod.main_async(args))
    out = capsys.readouterr().out

    # 1. ppk-pair PM was acknowledged
    assert "|/pm ppkagent, ppk-pair-ack 42" in events_log["sent"]

    # 2. Because accept #1 timed out before new_battle.get(), pair_state["step"] did NOT advance:
    #    accept #1 and accept #2 both sent the exact same pair=0/L0 team!
    species_names = ["Torkoal", "Pelipper", "Incineroar"]
    w = [1.0, 1.0, 1.0]
    exp_p0_l0 = species_names[mod.paired_team_index(42, 0, 1, w)]
    exp_p0_l1 = species_names[mod.paired_team_index(42, 0, 0, w)]
    exp_p1_l0 = species_names[mod.paired_team_index(42, 1, 1, w)]
    assert events_log["teams_sent"] == [exp_p0_l0, exp_p0_l0, exp_p0_l1, exp_p1_l0]

    # 3. Timed-out battle (b-timeout) STILL called client.leave() in finally, alongside b-tie and b-win
    assert events_log["left"] == ["b-timeout", "b-tie", "b-win"]

    # 4. Tie was logged as TIE and counted separately from losses (0-0-1, then 1-0-1 on WIN)
    assert "TIE vs ppkagent" in out
    assert "total=0-0-1" in out
    assert "WIN vs ppkagent" in out
    assert "total=1-0-1" in out
