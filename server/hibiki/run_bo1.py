"""Bo1 Pokémon Champions runner for `HibikiDev/openVGCengine` (v0.3.0 / ckpt_61000).

Connects Hibiki's official `BaseClient` + `Agent` + `LiveSearch` (`S256n`, `reply_policy`,
`preview_head`, `value_bring=0.25`, `closed_sheet_search=True`) to our local `--no-security`
Showdown server (`ws://192.168.1.49:8018/showdown/websocket`) for exact paired Bo1 benchmarks
in either Open Team Sheets (`--ots`) or true symmetric Closed Team Sheets (`--no-ots`).

Paired team swaps follow `ppk-showdown`: its `ppk-pair <seed>` PM (sent before each benchmark's
first challenge) restarts the schedule at pair 0 with that seed, and `ppk-unpair` switches to
weighted random teams, so one running container serves any number of benchmarks. The team pool
must still be the same on both sides (`--team-pool` here, `--teams` there).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any


# Expects openVGCengine repo root via --openvgc-root (default /hibiki)
def _add_paths(root: Path) -> None:
    for p in (root / "trainer", root / "suite"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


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


def _normalize_set(mon: dict[str, Any]) -> dict[str, Any]:
    stats = ("hp", "atk", "def", "spa", "spd", "spe")
    evs_in = mon.get("evs") or {}
    ivs_in = mon.get("ivs") or {}
    return {
        "name": mon.get("name") or mon["species"],
        "species": mon["species"],
        "item": mon.get("item") or "",
        "ability": mon.get("ability") or "",
        "moves": list(mon.get("moves") or ()),
        "nature": mon.get("nature") or "",
        "evs": {k: int(evs_in.get(k) or 0) for k in stats},
        "ivs": {k: 31 if ivs_in.get(k) is None else int(ivs_in[k]) for k in stats},
        "gender": mon.get("gender") or "",
        "level": int(mon.get("level") or 50),
    }


def load_team_pool(path: Path, parse_paste) -> tuple[list[tuple[list[dict[str, Any]], str]], list[float]]:
    """Load either a ppokemon JSON pool (`teams` = list of set-dict lists) or an openVGCengine
    format bucket (`teams` = list of `{label, src, weight}` pastes)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_teams = data["teams"] if isinstance(data, dict) else data
    archetypes = data.get("archetypes", []) if isinstance(data, dict) else []
    parsed: list[tuple[list[dict[str, Any]], str]] = []
    weights: list[float] = []
    for idx, entry in enumerate(raw_teams):
        if isinstance(entry, dict) and "src" in entry:
            sets = [_normalize_set(m) for m in parse_paste(entry["src"])]
            label = str(entry.get("label") or f"team_{idx}")
            w = float(entry.get("weight", 1.0))
        elif isinstance(entry, list):
            sets = [_normalize_set(m) for m in entry]
            label = str(archetypes[idx].get("label", f"team_{idx}")) if idx < len(archetypes) else f"team_{idx}"
            w = float(archetypes[idx].get("weight", 1.0)) if idx < len(archetypes) else 1.0
        else:
            raise ValueError(f"Unsupported team entry at index {idx} in {path}")
        parsed.append((sets, label))
        weights.append(w)
    if not parsed:
        raise ValueError(f"{path}: empty team pool")
    return parsed, weights


def export_ppk_pool(src_path: Path, dst_path: Path, parse_paste) -> None:
    """Convert an openVGCengine format bucket JSON into a `ppokemon` JSON pool file."""
    parsed, weights = load_team_pool(src_path, parse_paste)
    payload = {
        "source": str(src_path),
        "archetypes": [{"label": lbl, "weight": w} for (_, lbl), w in zip(parsed, weights)],
        "teams": [sets for sets, _ in parsed],
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"Exported {len(parsed)} teams from {src_path} -> {dst_path}", flush=True)


async def main_async(args: argparse.Namespace) -> None:
    root = Path(args.openvgc_root).resolve()
    _add_paths(root)

    from vgc_trainer import gpu_lock
    from vgc_trainer.showdown import belief
    from vgc_trainer.showdown.agent import Agent
    from vgc_trainer.showdown.battle import BaseClient
    from vgc_trainer.showdown.live_search import SEARCH_ARMS, LiveSearch
    from vgc_trainer.showdown.teams import pack, parse_paste
    from vgc_trainer.showdown.tracker import to_id

    if args.export_ppk_pool:
        export_ppk_pool(Path(args.team_pool), Path(args.export_ppk_pool), parse_paste)
        return

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.WARNING),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    pool, weights = load_team_pool(Path(args.team_pool), parse_paste)
    rng = random.Random(args.seed)

    # Resolve model paths (defaults match suite/pins.json in openVGCengine v0.3.0)
    models_dir = root / "models"
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpts = sorted(models_dir.glob("ckpt_*.pt"))
        if not ckpts:
            raise SystemExit(f"No ckpt_*.pt found in {models_dir}")
        ckpt_path = ckpts[-1]
    reply_path = Path(args.reply_policy) if args.reply_policy else (models_dir / "reply_policy.pt")
    preview_path = Path(args.preview_head) if args.preview_head else (models_dir / "preview_head.pt")

    agent = Agent(
        str(ckpt_path),
        args.device,
        seed=args.seed,
        temperature=args.temperature,
        min_p=args.min_p,
        closer=None if args.closer <= 0 else args.closer,
    )
    if args.value_bring > 0:
        on = agent.use_value_brings(args.value_bring)
        print(f"[Hibiki] value_bring={args.value_bring} ({'active' if on else 'unavailable'})", flush=True)
    gpu_lock.configure(args.device)

    # Paired schedule, re-armed live by `ppk-showdown`'s `ppk-pair <seed>` / `ppk-unpair` PMs.
    pair_state = {"enabled": bool(args.paired), "seed": int(args.seed), "step": 0}

    class PairedClient(BaseClient):
        async def on_server_line(self, parts: list[str]) -> None:
            await super().on_server_line(parts)
            # `|pm|<sender>|<receiver>|<body>`: handled here, before `_dispatch` queues any
            # challenge that follows it on the socket, so the next team already uses the new seed.
            if len(parts) < 5 or parts[1] != "pm":
                return
            sender = parts[2].strip().lstrip("+%@*#&~ ")
            if to_id(parts[3]) != to_id(self.username) or to_id(sender) == to_id(self.username):
                return
            body = "|".join(parts[4:]).strip()
            if body.startswith("ppk-pair "):
                try:
                    seed_val = int(body.split()[1])
                except (IndexError, ValueError):
                    return
                pair_state.update(enabled=True, seed=seed_val, step=0)
                print(f"[Hibiki] paired schedule armed by {sender}: seed={seed_val}", flush=True)
                await self.send(f"|/pm {to_id(sender)}, ppk-pair-ack {seed_val}")
            elif body == "ppk-unpair":
                pair_state["enabled"] = False
                print(f"[Hibiki] paired schedule disabled by {sender}", flush=True)
                await self.send(f"|/pm {to_id(sender)}, ppk-unpair-ack")

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    client = PairedClient(
        args.websocket_uri,
        args.ps_username,
        agent,
        pool[0][0],
        fmt=formats[0],
        formats=formats,
    )
    client.request_timer = False
    client.ots_for = defaultdict(lambda: bool(args.ots))
    client.timer_for = defaultdict(lambda: False)
    client.teams = [t for t, _ in pool]
    if args.search_deadline > 0:
        client.search_deadline = args.search_deadline

    if args.search != "off":
        k, m = map(int, args.search.split(","))
        client.live_search = LiveSearch(agent, k, m, seed=args.seed, score="value", cand_temp=args.cand_temp)
        if reply_path.is_file():
            client.live_search.load_reply_policy(str(reply_path))
        if preview_path.is_file():
            client.live_search.load_foe_preview(str(preview_path))
        client.closed_sheet_search = belief.DEX.exists() and any(belief.PRIORS.glob("*.json"))
    if preview_path.is_file():
        client.lead_preview = client.agent.load_preview_head(str(preview_path))
    client.search_arms = [SEARCH_ARMS[args.search_arm]]
    client.closed_search_arms = [SEARCH_ARMS[args.search_arm]]
    client.reply_temps = [1.0]
    client.closed_reply_temps = [1.0]
    client.lead_arms = [args.lead_arm]

    print(
        f"openVGCengine Bo1 ready: user={args.ps_username} ckpt={ckpt_path.name} device={args.device} "
        f"formats={formats} ots={bool(args.ots)} search={args.search}({args.search_arm}) "
        f"closed_search={client.closed_sheet_search} teams={len(pool)} paired={pair_state['enabled']} "
        f"seed={pair_state['seed']} (ppk-pair PMs re-arm)",
        flush=True,
    )

    await client.connect()
    print(f"[Hibiki] logged in as {args.ps_username} on {args.websocket_uri}", flush=True)

    wins = losses = ties = errors = 0

    def _peek_team() -> tuple[list[dict[str, Any]], str, str, bool]:
        if pair_state["enabled"]:
            pair_idx, leg = divmod(pair_state["step"], 2)
            # Challenger (`ppk-showdown`) plays slot 0 then slot 1; acceptor plays slot 1 then slot 0.
            slot = 1 - leg
            idx_t = paired_team_index(pair_state["seed"], pair_idx, slot, weights)
            sets, label = pool[idx_t]
            return sets, label, f" pair={pair_idx}/L{leg}", True
        sets, label = rng.choices(pool, weights=weights, k=1)[0]
        return sets, label, "", False

    async def _reconnect() -> None:
        ws = getattr(client, "ws", None)
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
        for delay in (1.0, 2.0, 4.0, 8.0, 15.0):
            try:
                await client.connect()
                print(f"[Hibiki] reconnected as {args.ps_username} on {args.websocket_uri}", flush=True)
                return
            except Exception as rec_err:
                print(
                    f"[Hibiki] reconnect failed ({type(rec_err).__name__}: {rec_err}); retrying in {delay:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
                await asyncio.sleep(delay)
        await client.connect()

    def _ws_disconnected() -> bool:
        ws = getattr(client, "ws", None)
        if ws is None:
            return True
        if getattr(ws, "closed", False):
            return True
        state = getattr(ws, "state", None)
        return str(state).upper().endswith("CLOSED")

    for game_idx in range(1, args.run_count + 1):
        battle = None
        try:
            # Wait for the next challenge, skipping duplicate queue entries from |updatechallenges| + |pm|
            user, _fmt = await client.challenges.get()
            while not client.challenges.empty():
                u2, f2 = client.challenges.get_nowait()
                if to_id(u2) != to_id(user):
                    await client.challenges.put((u2, f2))
                    break
            sets, label, pair_tag, was_paired = _peek_team()
            client.team = sets
            client.ots_for[to_id(user)] = bool(args.ots)
            client.started = True
            client.last_popup = ""
            await client.send(f"|/utm {pack(sets)}")
            await client.send(f"|/accept {user}")
            battle = await asyncio.wait_for(client.new_battle.get(), 30.0)
            if was_paired and pair_state["enabled"]:
                pair_state["step"] += 1
            if not args.ots:
                # Skip the 15-tick OTS wait timer since we intentionally reject OTS in CTS mode.
                battle.ots = False
                battle._preview_waits = 15
            # Drain any duplicate queued notifications for THIS challenge while the battle is active
            # (never after battle.done, or we would swallow the next battle's challenge!).
            while not client.challenges.empty():
                u2, f2 = client.challenges.get_nowait()
                if to_id(u2) != to_id(user):
                    await client.challenges.put((u2, f2))
                    break
            try:
                result = await asyncio.wait_for(battle.done, args.battle_timeout)
            finally:
                try:
                    await client.leave(battle)
                except Exception:
                    pass
            winner_id = to_id(result.winner or "")
            if winner_id == to_id(args.ps_username):
                wins += 1
                outcome = "WIN"
            elif not winner_id:
                ties += 1
                outcome = "TIE"
            else:
                losses += 1
                outcome = "LOSS"
            err_note = f" errs={len(result.errors)}" if result.errors else ""
            print(
                f"[Hibiki #{game_idx}] {outcome} vs {user} (t={result.turns}, ots={battle.ots}, "
                f"team={label}{pair_tag}{err_note}) total={wins}-{losses}-{ties}",
                flush=True,
            )
        except Exception as e:
            errors += 1
            print(f"[Hibiki #{game_idx}] ERROR: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            traceback.print_exc()
            if isinstance(e, (ConnectionError, OSError)) or "closed" in str(e).lower() or _ws_disconnected():
                await _reconnect()
            else:
                await asyncio.sleep(1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Bo1 Showdown runner for HibikiDev/openVGCengine")
    ap.add_argument("--openvgc-root", default="/hibiki")
    ap.add_argument("--websocket-uri", default="ws://192.168.1.49:8018/showdown/websocket")
    ap.add_argument("--ps-username", default="hibiki1")
    ap.add_argument("--formats", default="gen9championsvgc2026regmd,gen9championsvgc2026regmc")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--reply-policy", default="")
    ap.add_argument("--preview-head", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ots", action=argparse.BooleanOptionalAction, default=False,
                    help="accept Open Team Sheets (default False = true symmetric Closed Team Sheets)")
    ap.add_argument("--search", default="8,8", help="'k,m' for LiveSearch or 'off' for fast raw policy")
    ap.add_argument("--search-arm", default="S256n")
    ap.add_argument("--lead-arm", default="v3")
    ap.add_argument("--cand-temp", type=float, default=2.0)
    ap.add_argument("--value-bring", type=float, default=0.25)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--closer", type=float, default=0.9)
    ap.add_argument("--search-deadline", type=float, default=45.0)
    ap.add_argument("--team-pool", default="/teams/teams_meta.json")
    ap.add_argument("--export-ppk-pool", default="", help="convert --team-pool to ppokemon JSON format and exit")
    ap.add_argument("--paired", action=argparse.BooleanOptionalAction, default=True,
                    help="start in paired team-swap mode (ppk-pair / ppk-unpair PMs switch it live)")
    ap.add_argument("--seed", type=int, default=1,
                    help="agent/search seed and initial pair seed (a ppk-pair <seed> PM replaces the pair seed)")
    ap.add_argument("--run-count", type=int, default=1000000)
    ap.add_argument("--battle-timeout", type=float, default=600.0)
    ap.add_argument("--log-level", default="WARNING")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
