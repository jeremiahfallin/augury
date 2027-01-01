"""Benchmark an agent against Showdown bots on a local server (see `showdown.py`).

    uv run --group showdown ppk-showdown runs/<run>/latest.pt --opponent heuristic
    uv run --group showdown ppk-showdown runs/<run>/latest.pt --challenge hibiki --teams runs/hibiki_pool_regmd.json --search
    uv run --group showdown ppk-showdown random --opponent maxbp --battles 20    # the bridge alone

Defaults to 1,000 paired battles (`--battles 1000`). Multiple parallel workers (`--workers`) shard
paired battles across separate processes (and across `hibiki1..hibikiN` when challenging a worker
pool via `--challenge hibiki` or `--challenge hibiki1,hibiki2,...`) and merge all outcomes into one
`battles.jsonl` and `summary.json` with exact paired 95% CIs.

Our agent plays as a poke-env player named `ppk...`, deciding from the engine battle the
server's `|ppkmirror|` messages keep in step. The opponent is a poke-env baseline that plays
doubles: `random` (RandomPlayer), `maxbp` (MaxBasePowerPlayer) or `heuristic`
(SimpleHeuristicsPlayer), or an external Showdown bot (`--challenge`). By default (`--paired`),
each team matchup `(T1, T2)` is played twice with teams swapped so both bots play both sides
of the matchup. The server is `server/showdown.sh` on tower.

Before every decision the server's request is checked against the engine's. A battle the
mirror can't follow (an engine bug: a refused choice, a panic, a different request) is
forfeited, written to `<out>/desync-*.json` with its input log, and left out of the win
rate. Results go to `<out>/battles.jsonl`.
"""

import argparse
import asyncio
import contextlib
import json
import logging
import random
import secrets
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np
import ppk_py
import torch
from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder, ForfeitBattleOrder
from poke_env.teambuilder import Teambuilder

from .actions import encode_env_actions
from .agent import load_agent
from .arena import PolicyPlayer, split_paired_battles, strip_cli_flags
from .bring_value import load_bring_model
from .cts import SingleEnvCTSTracker
from .cts_belief import load_belief_model
from .engine import active_format_id, engine_commit, random_seed
from .features import check_engine
from .move_style import MoveStyleCounter, format_style_table
from .search import MatrixSearcher, SearchConfig
from .showdown import (
    DEFAULT_SHOWDOWN_BATTLES,
    DEFAULT_SHOWDOWN_WORKERS,
    Mirror,
    MirrorError,
    canonical_request,
    challenge_label,
    merge_showdown_worker_outputs,
    pack_name,
    pack_team,
    paired_team_index,
    parse_mirror_line,
    resolve_showdown_workers,
    summarize_showdown_results,
    team_fingerprint,
    validator_refuses,
)
from .structured import check_structured_engine, observe_env_structured
from .teams import (
    LIMITLESS_REGMD_POOL_PATH,
    META_POOL_PATH,
    REGMD_META_POOL_PATH,
    active_meta_pool_path,
    build_team_pool,
    load_teams_json,
)
from .transformer import frozen_inference_tables

FORMAT = active_format_id()
DEFAULT_SERVER = "ws://192.168.1.49:8018/showdown/websocket"  # server/showdown.sh on tower
DEFAULT_BATTLES = DEFAULT_SHOWDOWN_BATTLES
DEFAULT_PARALLEL_WORKERS = DEFAULT_SHOWDOWN_WORKERS
OPPONENTS = {"random": RandomPlayer, "maxbp": MaxBasePowerPlayer, "heuristic": SimpleHeuristicsPlayer}

Decide = Callable[[ppk_py.Env, int, list[str]], str]


class PoolTeams(Teambuilder):
    """Teams drawn from a `ppk_py.TeamPool` (e.g. `meta`), or `ppk_py.random_team` when None."""

    def __init__(self, rng: random.Random, team_pool: ppk_py.TeamPool | None = None):
        self.rng = rng
        self.team_pool = team_pool

    def yield_team(self) -> str:
        if self.team_pool is not None:
            for _ in range(64):
                team = self.team_pool.team(self.rng.randrange(len(self.team_pool)))
                if not validator_refuses(team):
                    return pack_team(team)
            return pack_team(self.team_pool.team(self.rng.randrange(len(self.team_pool))))
        while validator_refuses(team := ppk_py.random_team(random_seed(self.rng))):
            pass
        return pack_team(team)


class QueuedTeams(Teambuilder):
    """Yields a pre-built sequence of packed Showdown teams in order (for paired team swaps)."""

    def __init__(self, packed_teams: list[str], fallback: Teambuilder | None = None):
        self._teams = list(packed_teams)
        self._idx = 0
        self._fallback = fallback

    def yield_team(self) -> str:
        if self._idx < len(self._teams):
            team = self._teams[self._idx]
            self._idx += 1
            return team
        if self._fallback is not None:
            return self._fallback.yield_team()
        return self._teams[-1]


def _build_paired_showdown_teams(
    teams_spec: str,
    battles: int,
    seed: int,
    rng: random.Random,
    team_pool: ppk_py.TeamPool | None,
) -> tuple[list[str], list[str], bool]:
    """Build paired `(ours_packed, opp_packed)` schedules so battles `(2m, 2m+1)` swap teams.

    For JSON pools (`"meta"` or a JSON path), uses `paired_team_index(seed, pair_idx, slot, weights)`
    matching `server/foulplay/run_bo1.py` bit-for-bit, and returns `uses_json_schedule=True`.
    """
    ours_packed: list[str] = []
    opp_packed: list[str] = []
    if teams_spec == "meta":
        json_path: Path | None = active_meta_pool_path()
    elif teams_spec == "meta_mc":
        json_path = META_POOL_PATH
    elif teams_spec == "meta_md":
        json_path = REGMD_META_POOL_PATH
    elif teams_spec == "limitless":
        json_path = LIMITLESS_REGMD_POOL_PATH
    elif teams_spec not in ("random", "mix", "vgc", "vgc_mix") and Path(teams_spec).is_file():
        json_path = Path(teams_spec)
    else:
        json_path = None
    if json_path is not None:
        raw_teams, weights = load_teams_json(json_path)
        packed_pool = [pack_team(t) for t in raw_teams]
        for b in range(battles):
            pair_idx, leg = divmod(b, 2)
            ia = paired_team_index(seed, pair_idx, 0, weights)
            ib = paired_team_index(seed, pair_idx, 1, weights)
            ours_packed.append(packed_pool[ia if leg == 0 else ib])
            opp_packed.append(packed_pool[ib if leg == 0 else ia])
        return ours_packed, opp_packed, True

    def _draw_valid_packed() -> str:
        if team_pool is not None:
            for _ in range(64):
                team = team_pool.team(rng.randrange(len(team_pool)))
                if not validator_refuses(team):
                    return pack_team(team)
            return pack_team(team_pool.team(rng.randrange(len(team_pool))))
        while validator_refuses(team := ppk_py.random_team(random_seed(rng))):
            pass
        return pack_team(team)

    for _ in range((battles + 1) // 2):
        ta = _draw_valid_packed()
        tb = _draw_valid_packed()
        ours_packed.append(ta)
        opp_packed.append(tb)
        if len(ours_packed) < battles:
            ours_packed.append(tb)
            opp_packed.append(ta)
    return ours_packed, opp_packed, False


class ChoiceOrder(BattleOrder):
    """A choice string exactly as the engine lists it (Showdown's canonical form)."""

    def __init__(self, choice: str):
        self.choice = choice

    @property
    def message(self) -> str:
        return f"/choose {self.choice}"


class TolerantParsing:
    """poke-env's battle tracking raises on some Champions protocol lines (e.g. `KeyError:
    'round'`). It parses a websocket message's lines in one go, so one bad line drops the rest
    of the message, possibly `|win|`, which would leave the battle open for good. This hands it
    one line at a time and skips a line it can't parse; `parse_errors` counts them."""

    parse_errors = 0

    async def _handle_battle_message(self, split_messages: list[list[str]]):
        room = split_messages[0]
        for parts in split_messages[1:]:
            try:
                await super()._handle_battle_message([room, parts])
            except Exception as e:
                self.parse_errors += 1
                self.logger.debug("poke-env couldn't parse %s: %r", "|".join(parts), e)


class MirrorPlayer(TolerantParsing, Player):
    """Plays with `decide(env, side, legal_choices)`, on the engine battle mirroring the server's."""

    DEFAULT_CHOICE_CHANCE = 0.0  # never let poke-env send "default" in our name

    def __init__(self, decide: Decide, out: Path, save_replays: str = "none",
                 cts_ingest: Callable[[ppk_py.Env, int, str], None] | None = None,
                 cts_cleanup: Callable[[ppk_py.Env], None] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.decide, self.out, self.save_replays = decide, out, save_replays
        self.cts_ingest = cts_ingest
        self.cts_cleanup = cts_cleanup
        self.mirrors: dict[str, Mirror] = {}
        self.failures: dict[str, str] = {}
        self.sent: dict[str, str] = {}  # the last choice we sent, per battle
        self._pending_lines: dict[str, list[str]] = {}
        self._ots_rejected: set[str] = set()
        self._preview_sent: set[str] = set()
        self._forfeit_sent: set[str] = set()
        self.results: list[dict] = []
        self.style_ours = MoveStyleCounter()
        self.style_opp = MoveStyleCounter()

    def fail(self, tag: str, why: str, request: dict | None = None, mirror: Mirror | None = None) -> None:
        if tag in self.failures:
            return
        self.failures[tag] = why
        mirror = mirror or self.mirrors.get(tag)
        record = None
        if mirror is not None:
            try:
                record = mirror.record()
            except Exception as e:  # pragma: no cover - a broken env
                record = f"record() failed: {e}"
        path = self.out / f"desync-{tag}.json"
        path.write_text(json.dumps({"battle": tag, "error": why, "our_last_choice": self.sent.get(tag),
                                    "request": request, "start": mirror.start if mirror else None,
                                    "record": record}, indent=1))
        self.logger.warning("%s: mirror failed, forfeiting (%s): %s", tag, path, why)

    async def _handle_battle_message(self, split_messages: list[list[str]]):
        # Our private |ppkmirror| lines never reach poke-env's battle parser. This runs before
        # any await, so mirror updates happen in the order the server sent them.
        tag = split_messages[0][0].lstrip(">")
        rest = [split_messages[0]]
        for parts in split_messages[1:]:
            msg = parse_mirror_line(parts) if parts else None
            if msg is None:
                if len(parts) > 2 and parts[1] == "error" and parts[2].startswith("[Invalid choice]"):
                    self.fail(tag, f"Showdown refused the engine's legal choice: {'|'.join(parts[2:])}")
                if (
                    (len(parts) == 1 and "rejected open team sheets." in parts[0])
                    or (len(parts) >= 3 and parts[1] == "error" and "rejected open team sheets" in parts[2])
                ):
                    self._ots_rejected.add(tag)
                if self.cts_ingest is not None and len(parts) >= 3:
                    self._pending_lines.setdefault(tag, []).append("|".join(parts))
                rest.append(parts)
                continue
            kind, data = msg
            try:
                if kind == "start":
                    self.mirrors[tag] = Mirror(data)
                elif kind == "choices" and tag in self.mirrors and tag not in self.failures:
                    self.mirrors[tag].commit(data)
            except Exception as e:  # MirrorError, or a panic building the Env
                self.fail(tag, f"{type(e).__name__}: {e}")
        if len(rest) > 1:
            await super()._handle_battle_message(rest)
        if self.accept_open_team_sheet and tag in self._ots_rejected and tag not in self._preview_sent:
            # poke-env drops a "rejected open team sheets." line that arrives before the
            # teamPreview |request| and then waits forever for |showteam| or another rejection.
            battle = self._battles.get(tag)
            if battle is not None and battle.teampreview and not battle.finished:
                await self._handle_battle_request(battle)

    def _order(self, battle) -> BattleOrder:
        tag = battle.battle_tag
        mirror = self.mirrors.get(tag)
        if mirror is None and tag not in self.failures:
            self.fail(tag, "no |ppkmirror|start message: is the server built with showdown/ppk-mirror.patch, "
                           "and does our name start with 'ppk'?")
        if tag in self.failures:
            return ForfeitBattleOrder()
        side = 0 if battle.player_role == "p1" else 1
        try:
            mirror.check(side, battle.last_request)
            if self.cts_ingest is not None:
                for line in self._pending_lines.pop(tag, ()):
                    self.cts_ingest(mirror.env, side, line)
            choice = self.decide(mirror.env, side, mirror.env.legal_choices(side))
            self.sent[tag] = choice
            return ChoiceOrder(choice)
        except MirrorError as e:
            self.fail(tag, str(e), battle.last_request)
        except Exception:  # never leave a battle hanging without a choice
            self.fail(tag, f"deciding failed:\n{traceback.format_exc()}", battle.last_request)
        return ForfeitBattleOrder()

    def choose_move(self, battle) -> BattleOrder:
        return self._order(battle)

    def teampreview(self, battle) -> str:
        tag = battle.battle_tag
        if tag in self.failures:
            if tag in self._forfeit_sent:
                return ""
            self._forfeit_sent.add(tag)
            return ForfeitBattleOrder().message
        if tag in self._preview_sent:
            return ""
        self._preview_sent.add(tag)
        order = self._order(battle)
        if isinstance(order, ForfeitBattleOrder):
            self._forfeit_sent.add(tag)
        return order.message

    def _battle_finished_callback(self, battle) -> None:
        tag = battle.battle_tag
        mirror = self.mirrors.pop(tag, None)
        side = 0 if battle.player_role == "p1" else 1
        result = {"battle": tag, "won": battle.won, "turns": battle.turn, "failure": self.failures.get(tag),
                  "commits": mirror.commits if mirror else 0, "checks": mirror.checks if mirror else 0,
                  "raw_commits": mirror.raw_commits if mirror else 0}
        if mirror is not None and battle.player_role in ("p1", "p2"):
            p1_fp = team_fingerprint(mirror.start["p1"]["team"])
            p2_fp = team_fingerprint(mirror.start["p2"]["team"])
            result["our_team_hash"] = p1_fp if side == 0 else p2_fp
            result["opp_team_hash"] = p2_fp if side == 0 else p1_fp
        if mirror is not None and result["failure"] is None:
            # The engine must have reached the same end, with the same winner.
            winner = mirror.env.winner
            ours = None if winner in (None, "") else (winner == f"p{side + 1}")
            if not mirror.env.done or ours != battle.won:
                result["failure"] = (f"end differs: server says won={battle.won}, engine done={mirror.env.done} "
                                     f"winner={winner!r}")
                self.fail(tag, result["failure"], mirror=mirror)
            else:
                self.style_ours.merge(mirror.style[side])
                self.style_opp.merge(mirror.style[1 - side])
                if self.save_replays == "all" or (self.save_replays == "losses" and battle.won is False):
                    rdir = self.out / "replays"
                    rdir.mkdir(parents=True, exist_ok=True)
                    try:
                        rec = mirror.record()
                    except Exception as e:
                        rec = {"error": str(e)}
                    (rdir / f"{tag}.json").write_text(json.dumps({
                        "battle": tag, "our_side": side, "won": battle.won,
                        "turns": battle.turn, "record": rec,
                    }, indent=1))
        self.sent.pop(tag, None)
        self._pending_lines.pop(tag, None)
        self._ots_rejected.discard(tag)
        self._preview_sent.discard(tag)
        self._forfeit_sent.discard(tag)
        if mirror is not None and self.cts_cleanup is not None:
            self.cts_cleanup(mirror.env)
        self.results.append(result)
        with open(self.out / "battles.jsonl", "a") as f:
            f.write(json.dumps(result) + "\n")


def without_default(base: type[Player]) -> type[Player]:
    """`base` (a poke-env baseline), except that it never sends Showdown's `default` choice.

    poke-env sends `default` when it finds no valid order (e.g. next to a Pokémon locked into
    Outrage). Showdown then fills the choice in itself, and the input log records it in a form
    that can't be replayed (a single-target move with no target): the engine can't follow it,
    and neither can Showdown replaying its own log. So instead, the baseline plays a random
    legal choice, from the engine battle our player mirrors (waiting for it to catch up with the
    server's request first). The same goes for a choice Showdown refused: poke-env would send
    it again (its data says Outrage takes no target; in Champions it does), and only escape
    with `default`. `substitutions` counts both.
    """

    class NoDefault(TolerantParsing, base):
        DEFAULT_CHOICE_CHANCE = 0.0

        def __init__(self, mirror_of: Callable[[str], Mirror | None], rng: random.Random, **kwargs):
            super().__init__(**kwargs)
            self.mirror_of, self.rng = mirror_of, rng
            self.substitutions = 0

        def choose_move(self, battle):
            order = super().choose_move(battle)
            if "default" not in order.message:
                return order
            return self._substitute(battle, order)

        async def _handle_battle_request(self, battle, maybe_default_order: bool = False):
            # maybe_default_order: Showdown refused the last choice for this request.
            if maybe_default_order and not battle._wait and not battle.teampreview:
                order = await self._substitute(battle, None)
                if order is not None:
                    await self.ps_client.send_message(order.message, battle.battle_tag)
                    return
            await super()._handle_battle_request(battle, maybe_default_order)

        async def _substitute(self, battle, order):
            side = 0 if battle.player_role == "p1" else 1
            want = canonical_request(battle.last_request)
            for _ in range(250):  # up to ~5 s for our player to apply the server's last commit
                mirror = self.mirror_of(battle.battle_tag)
                if mirror is not None and mirror.env.observation(side)["request"] == want:
                    self.substitutions += 1
                    return ChoiceOrder(self.rng.choice(mirror.env.legal_choices(side)))
                await asyncio.sleep(0.02)
            self.logger.warning("%s: no mirror to replace a default choice; sending it", battle.battle_tag)
            return order

    NoDefault.__name__ = f"{base.__name__}NoDefault"
    return NoDefault


def policy_decider(
    checkpoint: str,
    device: str,
    greedy: bool,
    loops: int | None = None,
    search_cfg: SearchConfig | None = None,
    seed: int = 1,
    value_checkpoint: str = "",
    belief_checkpoint: str = "",
    bring_checkpoint: str = "",
    bring_mode: str = "marginal",
    bring_temp: float = 0.25,
    cts: bool | None = None,
) -> tuple[Decide, dict]:
    check_engine()
    agent, info = load_agent(checkpoint, device)
    use_cts = bool(getattr(agent, "cts", False)) if cts is None else bool(cts)
    info["_cts_active"] = use_cts
    val_agent = load_agent(value_checkpoint, device)[0] if value_checkpoint else None
    info["_frozen_models"] = [m for m in (agent, val_agent) if m is not None]
    belief_model = load_belief_model(belief_checkpoint, device)[0] if belief_checkpoint else None
    bring_model = load_bring_model(bring_checkpoint, device)[0] if bring_checkpoint else None
    if getattr(agent, "needs_structured", False) or getattr(val_agent, "needs_structured", False) or bring_model is not None:
        check_structured_engine()
    if bring_model is not None:
        print(f"[bring] CTS BringValueTransformer active (mode={bring_mode}, temp={bring_temp}, ckpt={bring_checkpoint})", flush=True)
    if search_cfg is not None:
        search_cfg.cts = use_cts
        search_cfg.bring_mode = bring_mode
        search_cfg.bring_temp = bring_temp
        searcher = MatrixSearcher(
            agent, device, search_cfg, rng=random.Random(seed + 777),
            value_agent=val_agent, belief_model=belief_model, bring_model=bring_model,
        )
        if belief_model is not None:
            print(f"[search] Ataraxos autoregressive CTS belief model active ({belief_checkpoint})", flush=True)
        if searcher.value_world_stats:
            print(f"[search] V_world belief-conditioned leaf critic active ({value_checkpoint})", flush=True)
        if use_cts:
            print(f"[search] Closed Team Sheet (CTS) honest masking & world sampling active (prior={search_cfg.cts_prior})", flush=True)
        stats = {"ms": 0.0, "decisions": 0, "leaves": 0}

        def decide_search(env: ppk_py.Env, side: int, choices: list[str]) -> str:
            res = searcher.decide(env, side, choices)
            if res.leaves > 0:
                stats["ms"] += res.elapsed_ms
                stats["decisions"] += 1
                stats["leaves"] += res.leaves
            return res.choice

        info["_search_stats"] = stats
        if use_cts:
            info["_cts_ingest"] = searcher.ingest_showdown_line
            info["_cts_cleanup"] = searcher.clear_battle
        return decide_search, info

    player = PolicyPlayer(
        agent, device, greedy, amp=True, loops=loops,
        bring_model=bring_model, bring_mode=bring_mode, bring_temp=bring_temp,
        bring_rng=random.Random(seed + 555),
    )
    cts_trackers: dict[int, SingleEnvCTSTracker] = {}
    if use_cts:
        print("[policy] Closed Team Sheet (CTS) strict masking active", flush=True)

        def _cts_ingest(env: ppk_py.Env, side: int, line: str) -> None:
            tr = cts_trackers.setdefault(id(env), SingleEnvCTSTracker())
            tr.ingest_showdown_line(line, "p2" if side == 0 else "p1")

        def _cts_cleanup(env: ppk_py.Env) -> None:
            cts_trackers.pop(id(env), None)

        info["_cts_ingest"] = _cts_ingest
        info["_cts_cleanup"] = _cts_cleanup

    def decide(env: ppk_py.Env, side: int, choices: list[str]) -> str:
        obs = np.frombuffer(env.observation_array(side), dtype=np.float32).copy()
        comps = encode_env_actions(env, side, obs)
        if player.needs_structured:
            if use_cts:
                tr = cts_trackers.setdefault(id(env), SingleEnvCTSTracker())
                model_obs = tr.observe(env, side, obs)
            else:
                model_obs = observe_env_structured(env, side, obs)
        else:
            model_obs = obs
        idx, _, _ = player.act_single(model_obs, comps)
        return choices[idx]

    return decide, info


def random_decider(rng: random.Random) -> Decide:
    return lambda env, side, choices: rng.choice(choices)


def dump_stall(ours: MirrorPlayer, them: Player | None, out: Path) -> Path:
    """The unfinished battles, from both players' side, when the bench stops making progress."""
    open_battles = []
    for tag, battle in ours.battles.items():
        if battle.finished:
            continue
        theirs = them.battles.get(tag) if them is not None else None
        open_battles.append({"battle": tag, "turn": battle.turn, "failure": ours.failures.get(tag),
                             "mirrored": tag in ours.mirrors, "our_request": battle.last_request,
                             "their_request": theirs.last_request if theirs else None,
                             "engine_requests": [ours.mirrors[tag].env.observation(s)["request"] for s in (0, 1)]
                             if tag in ours.mirrors else None})
    path = out / f"stall-{time.strftime('%H%M%S')}.json"
    path.write_text(json.dumps(open_battles, indent=1))
    return path


def _fmt_win_rate(s: dict) -> str:
    wr = s.get("win_rate")
    ci = s.get("ci95")
    if wr is None:
        return "n/a"
    if ci is None:
        return f"{wr:.1%}"
    return f"{wr:.1%} +/- {ci:.1%}"


async def _forfeit_and_disconnect(ours: MirrorPlayer, them: Player | None) -> None:
    """Best-effort forfeit unfinished battles and close client sockets on stall."""
    for player in (ours, them):
        if player is None:
            continue
        ps = getattr(player, "ps_client", None)
        if ps is None or getattr(ps, "loop", None) is None:
            continue
        for tag, battle in list(getattr(player, "battles", {}).items()):
            if not getattr(battle, "finished", True):
                try:
                    fut = asyncio.run_coroutine_threadsafe(ps.send_message("/forfeit", tag), ps.loop)
                    await asyncio.wait_for(asyncio.wrap_future(fut), timeout=2.0)
                except Exception:
                    pass
        try:
            stop_fn = getattr(ps, "stop_listening", None)
            if callable(stop_fn):
                fut = asyncio.run_coroutine_threadsafe(stop_fn(), ps.loop)
                await asyncio.wait_for(asyncio.wrap_future(fut), timeout=2.0)
        except Exception:
            pass


def _battle_progress(ours: MirrorPlayer) -> tuple[int, tuple[tuple[str, int], ...]]:
    """Snapshot `(n_finished, active_turns)` so active games advancing turns don't trip the stall guard."""
    active = tuple(sorted(
        (tag, int(getattr(b, "turn", 0)))
        for tag, b in getattr(ours, "battles", {}).items()
        if not getattr(b, "finished", False)
    ))
    return len(ours.results), active


async def _wait_with_stall_guard(task: asyncio.Task, ours: MirrorPlayer, them: Player | None,
                                 out: Path, stall_seconds: float, log_progress: bool = False,
                                 total: int = 0) -> None:
    done = len(ours.results)
    last_progress = _battle_progress(ours)
    last_change = time.monotonic()
    poll_s = min(1.0, max(0.05, float(stall_seconds) / 4.0)) if stall_seconds > 0 else 0.05
    stalled = False
    while not task.done():
        await asyncio.sleep(poll_s)
        cur_progress = _battle_progress(ours)
        if len(ours.results) != done:
            done = len(ours.results)
            last_progress = cur_progress
            last_change = time.monotonic()
            if log_progress:
                s = summarize(ours.results)
                wr_txt = f"{s['win_rate']:.1%}" if s.get("win_rate") is not None else "n/a"
                print(f"  [{done}/{total}] {s['wins']}-{s['losses']}-{s['ties']} "
                      f"({wr_txt}, desyncs={s['desyncs']})", flush=True)
            continue
        if cur_progress != last_progress:
            last_progress = cur_progress
            last_change = time.monotonic()
            continue
        if time.monotonic() - last_change >= stall_seconds:
            stalled = True
            path = dump_stall(ours, them, out)
            print(f"No battle progress in {stall_seconds:.0f} s: stopping; open battles in {path}", flush=True)
            task.cancel()
            break
    if stalled:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"Stalled battle task ended with {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        await _forfeit_and_disconnect(ours, them)
    else:
        await task


async def play(decide: Decide, opponent: str, battles: int, server: str, concurrent: int, out: Path,
               rng: random.Random, log_level: int, stall_seconds: float = 180,
               team_pool: ppk_py.TeamPool | None = None, username: str = "",
               battle_format: str = FORMAT, save_replays: str = "none",
               paired: bool = True, teams_spec: str = "random", seed: int = 1,
               cts_ingest: Callable[[ppk_py.Env, int, str], None] | None = None,
               cts_cleanup: Callable[[ppk_py.Env], None] | None = None,
               accept_open_team_sheet: bool = True) -> tuple[MirrorPlayer, Player]:
    config = ServerConfiguration(server, "https://play.pokemonshowdown.com/action.php?")
    tag = secrets.token_hex(3)
    common = {"battle_format": battle_format, "server_configuration": config, "max_concurrent_battles": concurrent,
              "accept_open_team_sheet": accept_open_team_sheet, "log_level": log_level}
    if paired:
        ours_packed, opp_packed, _ = _build_paired_showdown_teams(teams_spec, battles, seed, rng, team_pool)
        ours_tb: Teambuilder = QueuedTeams(ours_packed, fallback=PoolTeams(random.Random(rng.random()), team_pool))
        them_tb: Teambuilder = QueuedTeams(opp_packed, fallback=PoolTeams(random.Random(rng.random()), team_pool))
    else:
        ours_tb = PoolTeams(random.Random(rng.random()), team_pool)
        them_tb = PoolTeams(random.Random(rng.random()), team_pool)
    ours = MirrorPlayer(decide, out, save_replays=save_replays,
                        cts_ingest=cts_ingest, cts_cleanup=cts_cleanup,
                        account_configuration=AccountConfiguration(username or f"ppkagent{tag}", None),
                        team=ours_tb, **common)
    them = without_default(OPPONENTS[opponent])(
        ours.mirrors.get, random.Random(rng.random()),
        account_configuration=AccountConfiguration(f"{opponent[:6]}{tag}", None),
        team=them_tb, **common)
    task = asyncio.ensure_future(ours.battle_against(them, n_battles=battles))
    await _wait_with_stall_guard(task, ours, them, out, stall_seconds)
    return ours, them


async def _send_pair_pm_and_wait_ack(
    ours: MirrorPlayer,
    opponent_user: str,
    cmd: str,
    expected_ack: str,
    timeout: float = 5.0,
) -> bool:
    """Send a `ppk-pair` / `ppk-unpair` PM and wait briefly for the runner's ack PM."""
    ps = ours.ps_client
    want_sender = pack_name(opponent_user).lower()
    ack_event = asyncio.Event()
    main_loop = asyncio.get_running_loop()
    orig_handle = ps._handle_message

    async def _wrapped_handle(message: str):
        for line in message.splitlines():
            parts = line.split("|")
            if (
                len(parts) >= 5
                and parts[1] == "pm"
                and pack_name(parts[2]).lower() == want_sender
                and "|".join(parts[4:]).strip() == expected_ack
            ):
                main_loop.call_soon_threadsafe(ack_event.set)
        return await orig_handle(message)

    ps._handle_message = _wrapped_handle
    try:
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(
            ps.send_message(f"/pm {opponent_user}, {cmd}", ""), ps.loop,
        ))
        try:
            await asyncio.wait_for(ack_event.wait(), timeout=timeout)
            return True
        except TimeoutError:
            print(
                f"WARN: {opponent_user} did not acknowledge '{cmd}' (expected '{expected_ack}') "
                f"within {timeout:.1f}s; paired team schedule may be out of sync "
                f"(verify server/chat.ts PM patch and runner status)",
                file=sys.stderr,
                flush=True,
            )
            return False
    finally:
        if ps._handle_message is _wrapped_handle:
            ps._handle_message = orig_handle


async def play_external(decide: Decide, opponent_user: str, battles: int, server: str, concurrent: int, out: Path,
                        rng: random.Random, log_level: int, stall_seconds: float = 300,
                        team_pool: ppk_py.TeamPool | None = None, username: str = "",
                        battle_format: str = FORMAT, save_replays: str = "none",
                        paired: bool = True, teams_spec: str = "random", seed: int = 1,
                        cts_ingest: Callable[[ppk_py.Env, int, str], None] | None = None,
                        cts_cleanup: Callable[[ppk_py.Env], None] | None = None,
                        accept_open_team_sheet: bool = True) -> MirrorPlayer:
    """Challenge an external Showdown bot (e.g. foul-play-doubles) already logged in on `server`."""
    config = ServerConfiguration(server, "https://play.pokemonshowdown.com/action.php?")
    tag = secrets.token_hex(3)
    common = {"battle_format": battle_format, "server_configuration": config, "max_concurrent_battles": concurrent,
              "accept_open_team_sheet": accept_open_team_sheet, "log_level": log_level}
    uses_json = False
    if paired:
        ours_packed, _, uses_json = _build_paired_showdown_teams(teams_spec, battles, seed, rng, team_pool)
        ours_tb: Teambuilder = QueuedTeams(ours_packed, fallback=PoolTeams(random.Random(rng.random()), team_pool))
    else:
        ours_tb = PoolTeams(random.Random(rng.random()), team_pool)
    ours = MirrorPlayer(decide, out, save_replays=save_replays,
                        cts_ingest=cts_ingest, cts_cleanup=cts_cleanup,
                        account_configuration=AccountConfiguration(username or f"ppkagent{tag}", None),
                        team=ours_tb, **common)
    # `poke-env` runs `ps_client` on its dedicated background `POKE_LOOP`; bridge safely across loops.
    await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(ours.ps_client.logged_in.wait(), ours.ps_client.loop))
    if paired and uses_json:
        # Coordinate paired team-swap schedule with `server/foulplay/run_bo1.py` and
        # `server/hibiki/run_bo1.py` (ignored by other bots).
        await _send_pair_pm_and_wait_ack(ours, opponent_user, f"ppk-pair {seed}", f"ppk-pair-ack {seed}")
    elif not paired:
        await _send_pair_pm_and_wait_ack(ours, opponent_user, "ppk-unpair", "ppk-unpair-ack", timeout=3.0)
    task = asyncio.ensure_future(ours.send_challenges(opponent_user, n_challenges=battles))
    await _wait_with_stall_guard(task, ours, None, out, stall_seconds, log_progress=True, total=battles)
    return ours


summarize = summarize_showdown_results


def _stream_prefixed(pipe, prefix: str) -> None:
    try:
        for line in pipe:
            print(f"{prefix} {line}", end="", flush=True)
    finally:
        pipe.close()


def _run_parallel_showdown(
    args: argparse.Namespace,
    targets: list[str],
    shards: list[int],
    opp_label: str,
    out: Path,
    raw_argv: list[str],
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    workers_root = out / "_workers"
    workers_root.mkdir(parents=True, exist_ok=True)

    base_argv = strip_cli_flags(
        raw_argv,
        {"--workers", "--battles", "--seed", "--out", "--challenge", "--username", "--search-threads"},
    )
    per_worker_threads = args.search_threads or max(2, 16 // len(shards))

    procs: list[subprocess.Popen] = []
    threads: list[threading.Thread] = []
    worker_dirs: list[Path] = []
    worker_meta: list[dict] = []

    print(
        f"Launching {len(shards)} parallel Showdown workers for {sum(shards)} battles "
        f"({shards}) vs {targets or args.opponent} -> {out}",
        flush=True,
    )
    t0 = time.time()
    try:
        for i, shard_battles in enumerate(shards):
            w_idx = i + 1
            w_seed = args.seed + i
            w_dir = workers_root / f"w{w_idx}"
            cmd = [
                sys.executable, "-m", "ppokemon_rl.showdown_bench",
                *base_argv,
                "--workers", "1",
                "--battles", str(shard_battles),
                "--seed", str(w_seed),
                "--out", str(w_dir),
            ]
            w_opp = args.opponent
            if targets:
                w_opp = targets[i]
                cmd.extend(["--challenge", w_opp])
            if args.username:
                cmd.extend(["--username", f"{args.username}w{w_idx}"])
            if args.search:
                cmd.extend(["--search-threads", str(per_worker_threads)])
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            procs.append(proc)
            worker_dirs.append(w_dir)
            worker_meta.append({"worker": w_idx, "opponent": w_opp, "seed": w_seed, "target_battles": shard_battles})
            th = threading.Thread(target=_stream_prefixed, args=(proc.stdout, f"[w{w_idx}:{w_opp}]"), daemon=True)
            th.start()
            threads.append(th)

        rcs = [p.wait() for p in procs]
        for th in threads:
            th.join(timeout=5.0)
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                p.kill()
        raise

    for meta, rc in zip(worker_meta, rcs):
        meta["rc"] = rc

    wall_s = time.time() - t0
    base_cfg: dict = {}
    for w_dir in worker_dirs:
        cfg_path = w_dir / "config.json"
        if cfg_path.is_file():
            base_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            break
    base_cfg.update({
        "checkpoint": args.checkpoint,
        "opponent": opp_label,
        "opponents": targets or [args.opponent],
        "teams": args.teams,
        "paired": args.paired,
        "battles": sum(shards),
        "workers": len(shards),
        "seed": args.seed,
        "seeds": [args.seed + i for i in range(len(shards))],
        "server": args.server,
    })
    (out / "config.json").write_text(json.dumps(base_cfg, indent=1))

    s = merge_showdown_worker_outputs(out, worker_dirs, worker_meta, wall_s)
    (out / "summary.json").write_text(json.dumps(s, indent=1, allow_nan=False))

    failed = [m["worker"] for m in worker_meta if m["rc"] != 0]
    fail_note = f"; WARN workers {failed} exited nonzero" if failed else ""
    search_info = (f"; search {s['avg_search_ms']:.1f} ms/dec ({s['avg_search_leaves']:.0f} leaves)"
                   if "avg_search_ms" in s else "")
    pair_info = (f" [pairs {s['pair_wins']}W-{s['pair_splits']}S-{s['pair_losses']}L]"
                 if s.get("pairs") else "")
    print(f"{args.checkpoint} vs {opp_label} ({len(shards)} workers): {s['wins']} wins, {s['losses']} losses, {s['ties']} ties "
          f"in {s['counted']} battles: {_fmt_win_rate(s)}{pair_info}; "
          f"{s['desyncs']} battles the mirror couldn't follow (see {out}); "
          f"{s.get('opponent_defaults_replaced', 0)} opponent 'default' choices replaced; "
          f"{s['seconds']} s{search_info}{fail_note}", flush=True)
    ms = s.get("move_style")
    if isinstance(ms, dict) and ms.get("ours"):
        ours_lbl = "random" if args.checkpoint == "random" else Path(args.checkpoint).parent.name
        tbl = format_style_table(ms["ours"], ms.get("opponent"), ours_label=ours_lbl, opp_label=opp_label)
        if tbl:
            print(tbl, flush=True)
    if failed:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint", help="a checkpoint, or 'random' for a random legal choice")
    ap.add_argument("--opponent", choices=sorted(OPPONENTS), default="heuristic")
    ap.add_argument("--challenge", default="",
                    help="external Showdown username(s) to challenge (single name, comma list 'hibiki1,hibiki2,...', "
                         "or prefix 'hibiki' to auto-expand to hibiki1..hibiki4)")
    ap.add_argument("--format", default=FORMAT, help="Showdown battle format (e.g. append '@@@Force Open Team Sheets')")
    ap.add_argument("--username", default="", help="our Showdown username (must start with 'ppk' for mirror patch)")
    ap.add_argument("--teams", default="random", help="'random', 'meta', 'mix', or a JSON team pool path")
    ap.add_argument("--paired", action=argparse.BooleanOptionalAction, default=True,
                    help="swap teams across paired battles so both sides play each matchup")
    ap.add_argument("--battles", type=int, default=DEFAULT_BATTLES,
                    help=f"total battles to play (default {DEFAULT_BATTLES})")
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel worker processes (0 = auto: len(--challenge) / 4 for bare prefix or --search vs builtin, 1 otherwise)")
    ap.add_argument("--concurrent", type=int, default=0, help="battles at once per worker (default 1 for --challenge/--search, 8 otherwise)")
    ap.add_argument("--stall-seconds", type=float, default=180.0,
                    help="abort if no battle finishes or advances a turn in this many seconds")
    ap.add_argument("--server", default=DEFAULT_SERVER)
    ap.add_argument("--greedy", action="store_true", help="take the most likely choice instead of sampling")
    ap.add_argument("--loops", type=int, default=0, help="override recurrent loops for LoopedEntityTransformer (0 = default)")
    ap.add_argument("--cts", action=argparse.BooleanOptionalAction, default=None,
                    help="Closed Team Sheet mode (default: auto-enable if checkpoint was trained with --cts)")
    ap.add_argument("--cts-prior", default="meta",
                    help="CTS world-sampling prior: 'meta' (Reg M-C pool), 'none' (zero prior for unseen formats like Reg M-D), or a JSON pool path")
    ap.add_argument("--search-cts-temp", type=float, default=1.0, help="temperature for neural CTS world sampling")
    ap.add_argument("--search", action="store_true", help="enable Bayesian Nash 1-turn matrix search (`search.py`)")
    ap.add_argument("--search-k", type=int, default=10, help="top-K joint actions for `side` in matrix search")
    ap.add_argument("--search-my-screen-k", type=int, default=0,
                    help="Stage-1 coarse-to-fine own-candidate screening pool (> --search-k enables screening, e.g. 24)")
    ap.add_argument("--search-my-screen-seeds", type=int, default=2,
                    help="CRN seeds per cell during Stage-1 own-candidate screening")
    ap.add_argument("--search-opp-k", type=int, default=0, help="top-K opponent replies (0 = same as --search-k)")
    ap.add_argument("--search-opp-screen-k", type=int, default=0, help="Stage-1 Double-Oracle opponent screening pool (0 = off)")
    ap.add_argument("--search-opp-screen-seeds", type=int, default=2, help="CRN seeds per cell in Stage-1 opponent screening")
    ap.add_argument("--search-opp-aux-weight", type=float, default=0.3, help="weight of aux['opp'] in --search-opp-source blend")
    ap.add_argument("--search-seeds", type=int, default=16, help="total reseeded RNG rollouts per (a, b) cell")
    ap.add_argument("--search-worlds", type=int, default=2, help="honest OTS determinized hidden-info worlds")
    ap.add_argument("--search-crn", action=argparse.BooleanOptionalAction, default=True, help="share RNG seeds across cells (CRN)")
    ap.add_argument("--search-diverse", action=argparse.BooleanOptionalAction, default=True, help="reserve candidate slots for switch/protect/support/non-Mega")
    ap.add_argument("--search-det", action=argparse.BooleanOptionalAction, default=True, help="re-sample unrevealed opponent reserves")
    ap.add_argument("--search-spreads", action=argparse.BooleanOptionalAction, default=True, help="re-roll hidden opponent EV spreads")
    ap.add_argument("--search-belief", action=argparse.BooleanOptionalAction, default=True, help="Bayesian OTS prior + move-order & damage spread tracking")
    ap.add_argument("--search-opp-prior", type=float, default=0.0, help="blend weight toward opponent prior EV (0 = pure Nash)")
    ap.add_argument("--search-prior-bonus", type=float, default=0.0, help="PiKL log-prior bonus on our payoff rows (e.g. 0.04)")
    ap.add_argument("--search-prior-floor", type=float, default=0.002, help="minimum prior floor inside log() for PiKL")
    ap.add_argument("--search-min-prob", type=float, default=0.12, help="prune RM+ tail probabilities below this")
    ap.add_argument("--search-temp", type=float, default=0.5, help="equilibrium sampling temperature")
    ap.add_argument("--search-closer", type=float, default=0.0,
                    help="endgame closer threshold on raw_val (0=off; e.g. 0.45 switches to risk-averse deterministic closing)")
    ap.add_argument("--search-opp-source", choices=("policy", "aux", "blend"), default="policy")
    ap.add_argument("--search-depth2-alive", type=int, default=2, help="trigger selective depth-2 when both sides have <= N alive (0=off)")
    ap.add_argument("--search-depth2-vol", type=float, default=0.0,
                    help="trigger selective depth-2 when predicted 1-turn volatility >= threshold (0=off)")
    ap.add_argument("--search-depth2-vol-min-turn", type=int, default=1,
                    help="minimum turn for volatility-triggered depth-2 (default 1; e.g. 4 avoids T1-3 CTS overfitting)")
    ap.add_argument("--search-vol-seed-scale", type=float, default=0.0,
                    help="JEPAfish 3-tier seed budget scaling around --search-seeds by predicted volatility (0=off, e.g. 0.5)")
    ap.add_argument("--search-depth2-cells", type=int, default=4, help="top d2 x d2 cells refined to depth 2")
    ap.add_argument("--search-depth2-k", type=int, default=6, help="max candidate actions per side at ply 2")
    ap.add_argument("--search-depth2-seeds", type=int, default=4, help="CRN seeds per cell at ply 2")
    ap.add_argument("--search-depth2-children", type=int, default=0,
                    help="sampled ply-1 outcomes averaged per refined cell (0 = all, 1 = only the first, as before 2026-12-23)")
    ap.add_argument("--search-preview", action=argparse.BooleanOptionalAction, default=False, help="also search Team Preview")
    ap.add_argument("--search-preview-temp", type=float, default=-1.0,
                    help="Team Preview policy temperature when --search is active without --search-preview (<0=legacy, 0=greedy argmax, >0=sharpened)")
    ap.add_argument("--search-value-ckpt", default="", help="optional separate checkpoint for search leaf V_hat")
    ap.add_argument("--search-belief-ckpt", default="", help="optional Ataraxos autoregressive CTSBeliefTransformer checkpoint for CTS world sampling")
    ap.add_argument("--bring-ckpt", default="", help="optional dedicated CTS BringValueTransformer checkpoint for Team Preview")
    ap.add_argument("--bring-mode", choices=("marginal", "nash"), default="marginal", help="Team Preview selection mode for --bring-ckpt")
    ap.add_argument("--bring-temp", type=float, default=0.25, help="z-scored Boltzmann temperature for --bring-ckpt (0 = argmax)")
    ap.add_argument("--search-threads", type=int, default=0,
                    help="Rust VecEnv threads for parallel search (0 = 8 for 1 worker, auto-scaled for multi-worker)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-replays", choices=("none", "losses", "all"), default="none",
                    help="save deterministic mirror.record() JSON replays under <out>/replays/")
    ap.add_argument("--out", help="results folder (default runs/showdown-<checkpoint run>-<opponent>-<time>)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--verbose", action="store_true", help="log the protocol")
    args = ap.parse_args()
    if args.username and not args.username.lower().startswith("ppk"):
        ap.error("--username must start with 'ppk' so the local server emits |ppkmirror| lines")

    targets, n_workers = resolve_showdown_workers(args.challenge, args.workers, args.battles, args.search)
    shards = split_paired_battles(args.battles, n_workers, paired=args.paired)
    if targets:
        targets = targets[:len(shards)]
        opp_label = challenge_label(targets)
    else:
        opp_label = args.opponent
    run_name = "random" if args.checkpoint == "random" else Path(args.checkpoint).parent.name
    out = Path(args.out or f"runs/showdown-{run_name}-{opp_label}-{time.strftime('%Y%m%d-%H%M%S')}")

    if len(shards) > 1:
        _run_parallel_showdown(args, targets, shards, opp_label, out, sys.argv[1:])
        return

    challenge_user = targets[0] if targets else ""
    concurrent = args.concurrent or (1 if (challenge_user or args.search) else 8)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)  # the policy's sampling; torch's default seed differs every run

    search_cfg = None
    if args.search:
        search_cfg = SearchConfig(
            top_k=args.search_k,
            my_screen_k=args.search_my_screen_k,
            my_screen_seeds=args.search_my_screen_seeds,
            opp_top_k=args.search_opp_k,
            opp_screen_k=args.search_opp_screen_k,
            opp_screen_seeds=args.search_opp_screen_seeds,
            opp_aux_weight=args.search_opp_aux_weight,
            seeds=args.search_seeds,
            worlds=args.search_worlds,
            crn=args.search_crn,
            diverse_candidates=args.search_diverse,
            determinize=args.search_det,
            determinize_spreads=args.search_spreads,
            belief_tracking=args.search_belief,
            opp_prior_weight=args.search_opp_prior,
            prior_bonus=args.search_prior_bonus,
            prior_floor=args.search_prior_floor,
            min_prob=args.search_min_prob,
            temp=args.search_temp,
            closer_val=args.search_closer,
            opp_source=args.search_opp_source,
            depth2_max_alive=args.search_depth2_alive,
            depth2_vol_thresh=args.search_depth2_vol,
            depth2_vol_min_turn=args.search_depth2_vol_min_turn,
            vol_seed_scale=args.search_vol_seed_scale,
            depth2_cells=args.search_depth2_cells,
            depth2_k=args.search_depth2_k,
            depth2_seeds=args.search_depth2_seeds,
            depth2_children=args.search_depth2_children,
            search_preview=args.search_preview,
            preview_temp=args.search_preview_temp,
            bring_mode=args.bring_mode,
            bring_temp=args.bring_temp,
            greedy=args.greedy,
            threads=args.search_threads or 8,
            loops=args.loops or None,
            cts=bool(args.cts) if args.cts is not None else False,
            cts_belief_temp=args.search_cts_temp,
            cts_prior=args.cts_prior,
        )

    if args.checkpoint == "random":
        decide, info, name = random_decider(rng), {}, "random"
    else:
        decide, info = policy_decider(args.checkpoint, args.device, args.greedy, loops=args.loops or None,
                                      search_cfg=search_cfg, seed=args.seed,
                                      value_checkpoint=args.search_value_ckpt,
                                      belief_checkpoint=args.search_belief_ckpt,
                                      bring_checkpoint=args.bring_ckpt,
                                      bring_mode=args.bring_mode,
                                      bring_temp=args.bring_temp, cts=args.cts)
        name = Path(args.checkpoint).parent.name
    out.mkdir(parents=True, exist_ok=True)
    cts_active = bool(info.get("_cts_active", False)) or bool(args.cts)
    accept_ots = not cts_active
    config = {"checkpoint": args.checkpoint, "opponent": opp_label, "teams": args.teams, "paired": args.paired,
              "battles": args.battles, "greedy": args.greedy, "search": args.search, "cts": cts_active,
              "accept_open_team_sheet": accept_ots,
              "bring_checkpoint": args.bring_ckpt, "bring_mode": args.bring_mode, "bring_temp": args.bring_temp,
              "seed": args.seed, "server": args.server, "engine_commit": engine_commit(), "trained_on": info.get("engine_commit")}
    if search_cfg is not None:
        config["search_cfg"] = {
            "top_k": search_cfg.top_k,
            "my_screen_k": search_cfg.my_screen_k, "my_screen_seeds": search_cfg.my_screen_seeds,
            "opp_top_k": search_cfg.opp_top_k,
            "opp_screen_k": search_cfg.opp_screen_k, "opp_screen_seeds": search_cfg.opp_screen_seeds,
            "opp_aux_weight": search_cfg.opp_aux_weight,
            "seeds": search_cfg.seeds, "worlds": search_cfg.worlds, "crn": search_cfg.crn,
            "diverse_candidates": search_cfg.diverse_candidates,
            "determinize": search_cfg.determinize, "determinize_spreads": search_cfg.determinize_spreads,
            "belief_tracking": search_cfg.belief_tracking,
            "opp_prior_weight": search_cfg.opp_prior_weight, "prior_bonus": search_cfg.prior_bonus,
            "prior_floor": search_cfg.prior_floor, "min_prob": search_cfg.min_prob, "temp": search_cfg.temp,
            "closer_val": search_cfg.closer_val,
            "opp_source": search_cfg.opp_source, "depth2_max_alive": search_cfg.depth2_max_alive,
            "depth2_vol_thresh": search_cfg.depth2_vol_thresh,
            "depth2_vol_min_turn": search_cfg.depth2_vol_min_turn,
            "vol_seed_scale": search_cfg.vol_seed_scale,
            "depth2_cells": search_cfg.depth2_cells, "depth2_k": search_cfg.depth2_k,
            "depth2_seeds": search_cfg.depth2_seeds, "depth2_children": search_cfg.depth2_children,
            "search_preview": search_cfg.search_preview,
            "preview_temp": search_cfg.preview_temp,
            "cts_prior": search_cfg.cts_prior,
            "value_checkpoint": args.search_value_ckpt,
            "belief_checkpoint": args.search_belief_ckpt,
        }
    (out / "config.json").write_text(json.dumps(config, indent=1))
    print(f"Engine {config['engine_commit']}; {args.checkpoint} trained on {config['trained_on']}", flush=True)

    team_pool, _ = build_team_pool(args.teams, rng)
    t0 = time.time()
    log_level = logging.INFO if args.verbose else logging.WARNING
    cts_ingest = info.get("_cts_ingest")
    cts_cleanup = info.get("_cts_cleanup")
    with contextlib.ExitStack() as stack:
        use_amp = torch.device(args.device).type == "cuda"
        for m in info.get("_frozen_models") or ():
            stack.enter_context(frozen_inference_tables(m, amp=use_amp))
        if challenge_user:
            player = asyncio.run(play_external(decide, challenge_user, args.battles, args.server, concurrent, out,
                                               rng, log_level, stall_seconds=args.stall_seconds,
                                               team_pool=team_pool, username=args.username,
                                               battle_format=args.format, save_replays=args.save_replays,
                                               paired=args.paired, teams_spec=args.teams, seed=args.seed,
                                               cts_ingest=cts_ingest, cts_cleanup=cts_cleanup,
                                               accept_open_team_sheet=accept_ots))
            opponent = None
        else:
            player, opponent = asyncio.run(play(decide, args.opponent, args.battles, args.server, concurrent, out,
                                                rng, log_level, stall_seconds=args.stall_seconds,
                                                team_pool=team_pool, username=args.username,
                                                battle_format=args.format, save_replays=args.save_replays,
                                                paired=args.paired, teams_spec=args.teams, seed=args.seed,
                                                cts_ingest=cts_ingest, cts_cleanup=cts_cleanup,
                                                accept_open_team_sheet=accept_ots))
    s = summarize(player.results)
    s["seconds"] = round(time.time() - t0, 1)
    if "_search_stats" in info and info["_search_stats"]["decisions"] > 0:
        ss = info["_search_stats"]
        s["search_decisions"] = ss["decisions"]
        s["avg_search_ms"] = round(ss["ms"] / ss["decisions"], 2)
        s["avg_search_leaves"] = round(ss["leaves"] / ss["decisions"], 1)
    if player.style_ours.turns > 0 or player.style_opp.turns > 0:
        s["move_style"] = {
            "ours": player.style_ours.to_dict(),
            "opponent": player.style_opp.to_dict(),
        }
    if opponent is not None:
        s["opponent_defaults_replaced"] = opponent.substitutions
        s["poke_env_parse_errors"] = {"ours": player.parse_errors, "opponent": opponent.parse_errors}
    else:
        s["poke_env_parse_errors"] = {"ours": player.parse_errors}
    (out / "summary.json").write_text(json.dumps(s, indent=1, allow_nan=False))
    search_info = (f"; search {s['avg_search_ms']:.1f} ms/dec ({s['avg_search_leaves']:.0f} leaves)"
                   if "avg_search_ms" in s else "")
    pair_info = (f" [pairs {s['pair_wins']}W-{s['pair_splits']}S-{s['pair_losses']}L]"
                 if s.get("pairs") else "")
    print(f"{args.checkpoint} vs {opp_label}: {s['wins']} wins, {s['losses']} losses, {s['ties']} ties "
          f"in {s['counted']} battles: {_fmt_win_rate(s)}{pair_info}; "
          f"{s['desyncs']} battles the mirror couldn't follow (see {out}); "
          f"{s.get('opponent_defaults_replaced', 0)} opponent 'default' choices replaced; {s['seconds']} s{search_info}")
    if player.style_ours.turns > 0:
        tbl = format_style_table(player.style_ours, player.style_opp, ours_label=name, opp_label=opp_label)
        if tbl:
            print(tbl)


if __name__ == "__main__":
    main()
