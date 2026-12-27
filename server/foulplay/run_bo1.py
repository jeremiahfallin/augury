"""Bo1 Pokémon Champions (Reg M-C) runner for `pmariglia/foul-play-doubles` (champions branch).

Mounted into the `ppk-foul-play` Docker container so Foul Play Doubles can accept
`gen9championsvgc2026regmc` Bo1 challenges on our local `--no-security` Showdown server
(`ws://192.168.1.49:8018/showdown/websocket`) using the exact same Reg M-C tournament team pool
(`pools/teams_meta.json`) as our RL agent.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import random
import re
import sys
import traceback
from copy import deepcopy
from pathlib import Path

# Imported from /foul-play inside the container
import constants
from config import BotModes, FoulPlayConfig, SaveReplay, init_logging
from data.mods.apply_mods import apply_mods
from data.pkmn_sets import CUSTOM_SET_DATA, SmogonSets
from fp import run_battle
from fp.battle import Battle
from fp.search import main as search_main
from fp.websocket_client import PSWebsocketClient
from teams.load_team import load_team
from teams.team_converter import export_to_dict, export_to_packed

try:
    from websockets.exceptions import WebSocketException
except ImportError:
    WebSocketException = OSError

logger = logging.getLogger("foulplay_bo1")

STAT_LABELS = (("hp", "HP"), ("atk", "Atk"), ("def", "Def"), ("spa", "SpA"), ("spd", "SpD"), ("spe", "Spe"))


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def paired_team_index(seed: int, pair_idx: int, slot: int, weights: list[float]) -> int:
    """Version-independent deterministic weighted pool index matching `showdown.py`."""
    total = sum(weights)
    digest = hashlib.sha256(f"ppk-pair:{seed}:{pair_idx}:{slot}".encode()).digest()
    target = (int.from_bytes(digest[:8], "big") / (1 << 64)) * total
    acc = 0.0
    for idx, w in enumerate(weights):
        acc += w
        if target < acc:
            return idx
    return len(weights) - 1


def team_dicts_to_export(team: list[dict]) -> str:
    """Convert a list of Showdown/ppk set dicts into Showdown paste text for Foul Play."""
    blocks = []
    for mon in team:
        species = mon["species"]
        gender = mon.get("gender") or ""
        header = f"{species} ({gender})" if gender in ("M", "F") else species
        item = mon.get("item") or ""
        if item:
            header += f" @ {item}"
        lines = [header]
        if mon.get("ability"):
            lines.append(f"Ability: {mon['ability']}")
        level = mon.get("level")
        if level:
            lines.append(f"Level: {level}")
        if mon.get("shiny"):
            lines.append("Shiny: Yes")
        evs = mon.get("evs") or {}
        ev_parts = [f"{evs[k]} {lbl}" for k, lbl in STAT_LABELS if evs.get(k)]
        if ev_parts:
            lines.append("EVs: " + " / ".join(ev_parts))
        if mon.get("nature"):
            lines.append(f"{mon['nature']} Nature")
        ivs = mon.get("ivs") or {}
        iv_parts = [f"{ivs[k]} {lbl}" for k, lbl in STAT_LABELS if ivs.get(k) is not None and ivs[k] != 31]
        if iv_parts:
            lines.append("IVs: " + " / ".join(iv_parts))
        for move in mon.get("moves") or []:
            lines.append(f"- {move}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def load_json_pool(path: Path) -> tuple[list[tuple[str, list[dict], str]], list[float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_teams = data["teams"] if isinstance(data, dict) else data
    archetypes = data.get("archetypes", []) if isinstance(data, dict) else []
    weights = [float(a.get("weight", 1.0)) for a in archetypes] if len(archetypes) == len(raw_teams) else [1.0] * len(raw_teams)
    parsed = []
    for idx, team in enumerate(raw_teams):
        export = team_dicts_to_export(team)
        label = archetypes[idx].get("label", f"team_{idx}") if idx < len(archetypes) else f"team_{idx}"
        parsed.append((export_to_packed(export), export_to_dict(export), label))
    return parsed, weights


def patch_foul_play(tp_time_ms: int, no_security: bool) -> None:
    """Apply minimal runtime adapters for Bo1 local Showdown benchmarking without forking fp/."""
    # 1. Local --no-security login: skip play.pokemonshowdown.com/action.php when password is empty.
    if no_security:
        async def _local_login(self: PSWebsocketClient):
            logger.info("Logging in to local --no-security server as %s", self.username)
            await self.get_id_and_challstr()
            await self.send_message("", [f"/trn {self.username},0,"])
            await asyncio.sleep(0.5)

        PSWebsocketClient.login = _local_login

    # 2. Track incoming challenges across all receive_message calls (both |pm|.../challenge and
    # |updatechallenges|) so challenges sent while a previous battle is running are never dropped.
    orig_recv = PSWebsocketClient.receive_message

    async def _tracking_recv(self: PSWebsocketClient):
        msg = await orig_recv(self)
        pending = getattr(self, "_pending_challenges", None)
        if pending is None:
            pending = self._pending_challenges = {}
        want_user = _norm(self.username)
        for line in msg.split("\n"):
            parts = line.split("|")
            if len(parts) >= 3 and parts[1] == "updatechallenges":
                try:
                    data = json.loads(parts[2])
                    pending.clear()
                    pending.update(data.get("challengesFrom") or {})
                except (json.JSONDecodeError, TypeError, AttributeError):
                    pass
            elif len(parts) >= 5 and parts[1] == "pm" and _norm(parts[3]) == want_user:
                sender = parts[2].strip()
                body = parts[4].strip()
                if body.startswith("/challenge"):
                    fmt = parts[5].strip() if len(parts) >= 6 else ""
                    if fmt:
                        pending[sender] = fmt
                    else:
                        pending.pop(sender, None)
                elif body.startswith("ppk-pair "):
                    try:
                        seed_val = int(body.split()[1])
                    except (IndexError, ValueError):
                        pass
                    else:
                        self._pending_pair_cmd = ("pair", seed_val, sender)
                elif body == "ppk-unpair":
                    self._pending_pair_cmd = ("unpair", 0, sender)
        return msg

    PSWebsocketClient.receive_message = _tracking_recv

    async def _accept_challenge(self: PSWebsocketClient, battle_format: str, team: str, room_name,
                                on_pair_cmd=None):
        if room_name is not None:
            await self.join_room(room_name)
        await self.update_team(battle_format, team)
        logger.info("Waiting for %s challenge as %s", battle_format, self.username)
        want_user = _norm(self.username)
        want_fmt = _norm(battle_format.split("@@@")[0])

        async def _apply_pair_cmd() -> None:
            cmd = getattr(self, "_pending_pair_cmd", None)
            if cmd is None:
                return
            self._pending_pair_cmd = None
            kind, seed_val, sender = cmd
            if on_pair_cmd is not None:
                new_packed = on_pair_cmd(cmd)
                if new_packed is not None:
                    await self.update_team(battle_format, new_packed)
            ack = f"ppk-pair-ack {seed_val}" if kind == "pair" else "ppk-unpair-ack"
            await self.send_message("", [f"/pm {sender}, {ack}"])

        def _pop_pending() -> str | None:
            pending = getattr(self, "_pending_challenges", None) or {}
            for user, fmt in list(pending.items()):
                if _norm(fmt.split("@@@")[0]) == want_fmt:
                    pending.pop(user, None)
                    return user
            return None

        await _apply_pair_cmd()
        challenger = _pop_pending()
        while challenger is None:
            msg = await self.receive_message()
            await _apply_pair_cmd()
            challenger = _pop_pending()
            if challenger is not None:
                break
            for line in msg.split("\n"):
                parts = line.split("|")
                if (
                    len(parts) >= 6
                    and parts[1] == "pm"
                    and _norm(parts[3]) == want_user
                    and parts[4].startswith("/challenge")
                    and _norm(parts[5].split("@@@")[0]) == want_fmt
                ):
                    challenger = parts[2].strip()
                    break
        await self.send_message("", [f"/accept {challenger}"])

    PSWebsocketClient.accept_challenge = _accept_challenge

    # 3. Line-aware player-role detection & multi-frame |showteam| accumulation.
    async def _start_battle_common(ps_websocket_client: PSWebsocketClient, pokemon_battle_type: str):
        battle_tag, opponent_name = await run_battle.get_battle_tag_and_opponent(ps_websocket_client)
        battle = Battle(battle_tag)
        battle.opponent.account_name = opponent_name
        battle.generation = pokemon_battle_type[:4]
        want_opp = _norm(opponent_name)
        want_self = _norm(FoulPlayConfig.username)
        buffered = []
        deadline = asyncio.get_running_loop().time() + 30.0
        while True:
            rem = deadline - asyncio.get_running_loop().time()
            if rem <= 0:
                raise TimeoutError(f"Timed out waiting for |player| in {battle_tag}")
            msg = await asyncio.wait_for(ps_websocket_client.receive_message(), timeout=rem)
            buffered.append(msg)
            found = None
            for line in msg.split("\n"):
                parts = line.split("|")
                if len(parts) >= 2 and parts[1] in ("win", "tie", "deinit"):
                    raise RuntimeError(f"Battle {battle_tag} ended before |player| ({parts[1]})")
                if len(parts) >= 4 and parts[1] == "player":
                    who = _norm(parts[3])
                    if who == want_opp:
                        found = parts[2]
                        break
                    if who == want_self and parts[2] in constants.ID_LOOKUP:
                        found = constants.ID_LOOKUP[parts[2]]
                        break
            if found is not None:
                battle.opponent.name = found
                battle.user.name = constants.ID_LOOKUP[found]
                return battle, "\n".join(buffered)

    run_battle.start_battle_common = _start_battle_common

    async def _start_standard_battle(ps_websocket_client, pokemon_battle_type, first_battle,
                                     all_battle_data, team_dict):
        battle, msg = await run_battle.start_battle_common(ps_websocket_client, pokemon_battle_type)
        battle.user.team_dict = team_dict
        battle.battle_type = constants.STANDARD_BATTLE
        battle.previous_battle_data = all_battle_data

        # Accept optional Open Team Sheets on Bo1 Reg M-C so Showdown emits |showteam| for both sides.
        await ps_websocket_client.send_message(battle.battle_tag, ["/acceptopenteamsheets"])

        frames = [msg]
        prefix = f"|showteam|{battle.opponent.name}|"
        saw_tp = constants.START_TEAM_PREVIEW in msg
        showteam_line = next((line for line in msg.split("\n") if line.startswith(prefix)), None)
        deadline = asyncio.get_running_loop().time() + 30.0

        def _check_startup_abort(text: str) -> str | None:
            for line in text.split("\n"):
                if "rejected open team sheets" in line.lower():
                    return "ots_rejected"
                parts = line.split("|")
                if len(parts) >= 2 and parts[1] in ("win", "tie", "deinit"):
                    return f"ended:{parts[1]}"
            return None

        abort = _check_startup_abort(msg)
        while not (saw_tp and showteam_line is not None):
            if abort is not None:
                break
            rem = deadline - asyncio.get_running_loop().time()
            if rem <= 0:
                abort = "timeout"
                break
            try:
                msg = await asyncio.wait_for(ps_websocket_client.receive_message(), timeout=rem)
            except TimeoutError:
                abort = "timeout"
                break
            frames.append(msg)
            if constants.START_TEAM_PREVIEW in msg:
                saw_tp = True
            if showteam_line is None:
                showteam_line = next((line for line in msg.split("\n") if line.startswith(prefix)), None)
            abort = _check_startup_abort(msg)

        if abort is not None or showteam_line is None or not saw_tp:
            try:
                await ps_websocket_client.send_message(battle.battle_tag, ["/forfeit"])
                await ps_websocket_client.send_message("", [f"/leave {battle.battle_tag}"])
            except (TimeoutError, OSError, WebSocketException, RuntimeError):
                pass
            if abort == "ots_rejected":
                raise RuntimeError(
                    f"Battle {battle.battle_tag}: opponent rejected Open Team Sheets "
                    "(foul-play-doubles requires OTS; pass --no-cts to ppk-showdown)"
                )
            reason = abort or ("missing_showteam" if showteam_line is None else "missing_teampreview")
            raise RuntimeError(f"Battle {battle.battle_tag} aborted before battle start ({reason})")

        all_lines = "\n".join(frames).split("\n")
        battle.opponent.from_packed_string(showteam_line[len(prefix):])

        # Check if |request|{...} already arrived in our buffered startup frames before waiting.
        req_json = None
        for line in all_lines:
            parts = line.split("|")
            if len(parts) >= 3 and parts[1].strip() == "request" and parts[2].strip():
                req_json = json.loads(parts[2].strip("'"))
                break
        if req_json is not None:
            battle.request_json = req_json
            battle.user.initialize_first_turn_user_from_json(req_json)
            battle.rqid = req_json[constants.RQID]
        else:
            await run_battle.get_first_request_json(ps_websocket_client, battle)

        if first_battle:
            base_fmt = (FoulPlayConfig.smogon_stats or pokemon_battle_type).split("@@@")[0]
            SmogonSets.initialize(base_fmt, battle)

        SmogonSets.load_speed_ranges(battle)
        battle.user.reserve.insert(0, battle.user.slot_b.active)
        battle.user.reserve.insert(0, battle.user.slot_a.active)
        battle.user.slot_a.active = None
        battle.user.slot_b.active = None
        battle.check_mega_items()
        await run_battle.handle_team_preview(battle, ps_websocket_client)
        return battle

    run_battle.start_standard_battle = _start_standard_battle

    # 4. Ensure custom_set_data.json exists (gitignored in foul-play-doubles; {} falls back cleanly
    # to Smogon stats + Champions 0-32 SP default spreads) and guard Smogon HTTP fetches.
    custom_path = Path(CUSTOM_SET_DATA)
    if not custom_path.exists():
        custom_path.parent.mkdir(parents=True, exist_ok=True)
        custom_path.write_text("{}", encoding="utf-8")

    # SmogonSets is a singleton instance, so orig_get_json is already a bound method.
    orig_get_json = SmogonSets._get_smogon_stats_json

    def _safe_smogon_json(smogon_stats_url):
        try:
            return orig_get_json(smogon_stats_url)
        except Exception as e:
            logger.warning("Smogon stats unavailable for %s (%s); using bundled Champions sets/defaults",
                           smogon_stats_url, e)
            return {}

    SmogonSets._get_smogon_stats_json = _safe_smogon_json

    # 5. Optional team-preview MCTS time cap (default in champions branch is min(25000, 2*search_time_ms)).
    if tp_time_ms > 0:
        orig_tp = search_main.find_best_move_teampreview

        def _capped_tp(battle):
            saved = FoulPlayConfig.search_time_ms
            FoulPlayConfig.search_time_ms = max(50, tp_time_ms // 2)
            try:
                return orig_tp(battle)
            finally:
                FoulPlayConfig.search_time_ms = saved

        search_main.find_best_move_teampreview = _capped_tp
        run_battle.find_best_move_teampreview = _capped_tp


async def main_async(args: argparse.Namespace) -> None:
    FoulPlayConfig.websocket_uri = args.websocket_uri
    FoulPlayConfig.username = args.ps_username
    FoulPlayConfig.password = args.ps_password or None
    FoulPlayConfig.avatar = None
    FoulPlayConfig.bot_mode = BotModes.accept_challenge
    FoulPlayConfig.pokemon_format = args.pokemon_format
    FoulPlayConfig.smogon_stats = args.smogon_stats or None
    FoulPlayConfig.search_time_ms = args.search_time_ms
    FoulPlayConfig.parallelism = max(2, args.parallelism)
    FoulPlayConfig.run_count = args.run_count
    FoulPlayConfig.team_name = args.team_name
    FoulPlayConfig.team_leads = None
    FoulPlayConfig.team_list = None
    FoulPlayConfig.user_to_challenge = None
    FoulPlayConfig.save_replay = SaveReplay.never
    FoulPlayConfig.room_name = None
    FoulPlayConfig.log_level = args.log_level
    FoulPlayConfig.log_to_file = False

    init_logging(FoulPlayConfig.log_level, False)
    patch_foul_play(args.tp_time_ms, no_security=not bool(args.ps_password))
    apply_mods(FoulPlayConfig.pokemon_format)

    rng = random.Random(args.seed)
    pool, weights = load_json_pool(Path(args.team_pool)) if args.team_pool else (None, None)
    pair_state = {"enabled": bool(args.paired and pool is not None), "seed": int(args.seed), "step": 0}
    current_team: list = [None]

    def _pick_team():
        if pool is None:
            tp, td, tl = load_team(args.team_name)
            return tp, td, tl, ""
        if pair_state["enabled"]:
            pair_idx, leg = divmod(pair_state["step"], 2)
            # Challenger (`ppk-showdown`) plays slot 0 then slot 1; acceptor plays slot 1 then slot 0.
            slot = 1 - leg
            idx_t = paired_team_index(pair_state["seed"], pair_idx, slot, weights)
            pair_state["step"] += 1
            tp, td, tl = pool[idx_t]
            return tp, td, tl, f" pair={pair_idx}/L{leg}"
        tp, td, tl = rng.choices(pool, weights=weights, k=1)[0]
        return tp, td, tl, ""

    def _on_pair_cmd(cmd):
        if pool is None:
            return None
        kind, seed_val, sender = cmd
        if kind == "pair":
            pair_state["enabled"] = True
            pair_state["seed"] = int(seed_val)
            pair_state["step"] = 0
            current_team[0] = _pick_team()
            print(f"[FP] Paired schedule armed by {sender}: seed={seed_val} (next={current_team[0][2]}{current_team[0][3]})",
                  flush=True)
            return current_team[0][0]
        if kind == "unpair":
            pair_state["enabled"] = False
            current_team[0] = _pick_team()
            print(f"[FP] Paired schedule disabled by {sender}", flush=True)
            return current_team[0][0]
        return None

    print(
        f"foul-play-doubles Bo1 ready: user={args.ps_username} format={args.pokemon_format} "
        f"search={args.search_time_ms}ms tp={args.tp_time_ms or min(25000, args.search_time_ms * 2)}ms "
        f"parallelism={FoulPlayConfig.parallelism} teams={len(pool) if pool else args.team_name} "
        f"paired={pair_state['enabled']}",
        flush=True,
    )

    ws = await PSWebsocketClient.create(
        FoulPlayConfig.username, FoulPlayConfig.password, FoulPlayConfig.websocket_uri
    )
    await ws.login()

    wins = losses = errors = 0
    for idx in range(1, args.run_count + 1):
        current_team[0] = _pick_team()
        try:
            await ws.accept_challenge(
                FoulPlayConfig.pokemon_format, current_team[0][0], None, on_pair_cmd=_on_pair_cmd,
            )
            _team_packed, team_dict, team_label, pair_tag = current_team[0]
            winner, _, _ = await run_battle.pokemon_battle(
                ws,
                FoulPlayConfig.pokemon_format,
                "__bo1_no_room__",
                idx == 1,
                [],
                deepcopy(team_dict),
            )
            if _norm(winner or "") == _norm(FoulPlayConfig.username):
                wins += 1
                res = "WIN"
            else:
                losses += 1
                res = "LOSS"
            print(f"[FP #{idx}] {res} (team={team_label}{pair_tag}) total={wins}-{losses}", flush=True)
        except Exception as e:
            errors += 1
            print(f"[FP #{idx}] ERROR: {e}", file=sys.stderr, flush=True)
            traceback.print_exc()
            try:
                await ws.close()
            except (TimeoutError, OSError, WebSocketException, RuntimeError):
                pass
            await asyncio.sleep(1.0)
            ws = await PSWebsocketClient.create(
                FoulPlayConfig.username, FoulPlayConfig.password, FoulPlayConfig.websocket_uri
            )
            await ws.login()

    await ws.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Bo1 runner for foul-play-doubles (Champions Reg M-C)")
    ap.add_argument("--websocket-uri", default="ws://192.168.1.49:8018/showdown/websocket")
    ap.add_argument("--ps-username", default="foulplay")
    ap.add_argument("--ps-password", default="")
    ap.add_argument("--pokemon-format", default="gen9championsvgc2026regmc")
    ap.add_argument("--search-time-ms", type=int, default=1000)
    ap.add_argument("--tp-time-ms", type=int, default=3000)
    ap.add_argument("--parallelism", type=int, default=4)
    ap.add_argument("--run-count", type=int, default=1000000)
    ap.add_argument("--team-pool", default="/teams/teams_meta.json")
    ap.add_argument("--team-name", default=None)
    ap.add_argument("--smogon-stats", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--paired", action=argparse.BooleanOptionalAction, default=False,
                    help="start in paired team-swap mode (also auto-armed live via ppk-pair <seed> PM)")
    ap.add_argument("--log-level", default="WARNING")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
