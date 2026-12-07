"""Battles on a local Pokémon Showdown server, mirrored exactly by the engine.

The engine replays Showdown bug-for-bug: from a battle's seed, both teams and every
committed choice, a `ppk_py.Env` reaches the state the server's battle is in. A local server
built with `showdown/ppk-mirror.patch` (`server/showdown.sh`) sends exactly that, privately,
to players whose name starts with "ppk":

    |ppkmirror|start|{"formatid": ..., "seed": ..., "p1": {"team": [...]}, "p2": {"team": [...]}}
    |ppkmirror|choices|{"p1": "move thunderbolt +2, switch 3", "p2": null, "raw": {"p1": "move 1 2, switch 3"}}

`start` comes when both players are in; `choices` comes every time the server commits a
decision's choices (`null` for a side that waited; `raw` is each side's input as sent),
before the next request. So an agent
trained on the engine plays a server battle from the same observations it was trained on,
against any Showdown bot. Nothing is sent to the other player.

This module needs no poke-env: team packing, the mirror and its check against the server's
requests. `showdown_bench.py` has the players and the command line.
"""

import hashlib
import json
import math
import re

import ppk_py

from .engine import greninja_bond_legal

STATS = ("hp", "atk", "def", "spa", "spd", "spe")


def pack_name(name: str | None) -> str:
    """Showdown's `Teams.packName`: the name without anything but letters and digits."""
    return re.sub(r"[^A-Za-z0-9]+", "", name or "")


def pack_team(team: list[dict]) -> str:
    """A team of set dicts (as `ppk_py.random_team` returns) in Showdown's packed format,
    exactly as `Teams.pack` (`sim/teams.ts`) writes it. In Champions formats `evs` holds stat
    points."""
    mons = []
    for s in team:
        name = s.get("name") or s["species"]
        species = pack_name(s.get("species") or name)
        evs = s.get("evs") or {}
        ivs = s.get("ivs") or {}
        ev_field = ",".join(str(evs.get(k) or "") for k in STATS)
        iv_field = ",".join("" if ivs.get(k) in (None, 31) else str(ivs[k]) for k in STATS)
        level = s.get("level")
        fields = [
            name,
            "" if pack_name(name) == species else species,
            pack_name(s.get("item")),
            pack_name(s.get("ability")),
            ",".join(pack_name(m) for m in s["moves"]),
            s.get("nature") or "",
            "" if ev_field == ",,,,," else ev_field,
            s.get("gender") or "",
            "" if iv_field == ",,,,," else iv_field,
            "S" if s.get("shiny") else "",
            str(level) if level and level != 100 else "",
            "",  # happiness 255, no pokeball, hidden power, gigantamax, dynamax level or tera type
        ]
        mons.append("|".join(fields))
    return "]".join(mons)


def validator_refuses(team: list[dict]) -> bool:
    """Teams the engine's generator makes but the server's team validator refuses. The bench
    can't use them (poke-env never retries a refused challenge, so the run stalls). Under Reg M-C,
    Battle Bond Greninja rewrites to Greninja-Bond (`sim/team-validator.ts`), which M-C bans
    (about 1 team in 125 from `random_team`). Under Reg M-D, Greninja-Bond is legal."""
    if greninja_bond_legal():
        return False
    return any(pack_name(s["species"]).lower() == "greninja" and pack_name(s["ability"]).lower() == "battlebond"
               for s in team)


def team_fingerprint(team: list[dict]) -> str:
    """Canonical 16-hex-char fingerprint of a team's competitive specs for matching swapped pairs."""
    mons = []
    for s in team:
        evs = s.get("evs") or {}
        ivs = s.get("ivs") or {}
        mons.append((
            pack_name(s.get("species") or s.get("name")).lower(),
            pack_name(s.get("item")).lower(),
            pack_name(s.get("ability")).lower(),
            tuple(pack_name(m).lower() for m in (s.get("moves") or ())),
            pack_name(s.get("nature")).lower(),
            tuple(int(evs.get(k) or 0) for k in STATS),
            tuple(31 if ivs.get(k) is None else int(ivs[k]) for k in STATS),
            int(s.get("level") or 50),
            (s.get("gender") or "").upper(),
        ))
    payload = json.dumps(mons, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def paired_team_index(seed: int, pair_idx: int, slot: int, weights: list[float]) -> int:
    """Version-independent deterministic weighted pool index for `(seed, pair_idx, slot)`.

    Shared by `showdown_bench.py` and `server/foulplay/run_bo1.py` so both sides draw identical
    `(team_a, team_b)` pairs across Python versions without sharing RNG state.
    """
    total = sum(weights)
    digest = hashlib.sha256(f"ppk-pair:{seed}:{pair_idx}:{slot}".encode()).digest()
    target = (int.from_bytes(digest[:8], "big") / (1 << 64)) * total
    acc = 0.0
    for idx, w in enumerate(weights):
        acc += w
        if target < acc:
            return idx
    return len(weights) - 1


def summarize_showdown_results(results: list[dict]) -> dict:
    """Summarize Showdown benchmark results, auto-detecting swapped team pairs via fingerprints."""
    clean = [r for r in results if r["failure"] is None]
    wins = sum(r["won"] is True for r in clean)
    losses = sum(r["won"] is False for r in clean)
    ties = len(clean) - wins - losses
    n = len(clean)
    p = (wins + 0.5 * ties) / n if n else float("nan")

    unmatched: dict[tuple[str, str], list[float]] = {}
    pair_means: list[float] = []
    pair_wins = pair_splits = pair_losses = 0
    for r in clean:
        oh, th = r.get("our_team_hash"), r.get("opp_team_hash")
        if not oh or not th:
            continue
        sc = 1.0 if r["won"] is True else (0.0 if r["won"] is False else 0.5)
        rev = (th, oh)
        if unmatched.get(rev):
            s0 = unmatched[rev].pop(0)
            m = 0.5 * (s0 + sc)
            pair_means.append(m)
            if m > 0.5:
                pair_wins += 1
            elif m < 0.5:
                pair_losses += 1
            else:
                pair_splits += 1
        else:
            unmatched.setdefault((oh, th), []).append(sc)

    n_pairs = len(pair_means)
    if n_pairs >= 2 and 2 * n_pairs == n:
        mean_s = sum(pair_means) / n_pairs
        var_s = sum((x - mean_s) ** 2 for x in pair_means) / (n_pairs - 1)
        ci = 1.96 * math.sqrt(var_s / n_pairs)
        paired_ci = True
    else:
        ci = 1.96 * math.sqrt(p * (1 - p) / n) if n else float("nan")
        paired_ci = False

    out: dict = {
        "battles": len(results),
        "counted": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "desyncs": len(results) - n,
        "win_rate": p,
        "ci95": ci,
        "paired": n_pairs > 0,
    }
    if n_pairs > 0:
        out |= {
            "pairs": n_pairs,
            "pair_wins": pair_wins,
            "pair_splits": pair_splits,
            "pair_losses": pair_losses,
            "paired_ci": paired_ci,
        }
    return out


def canonical_request(request: dict | None) -> dict | None:
    """A Showdown `|request|` in the canonical form the fuzz harness compares
    (`harness/snapshot.mjs` `canonicalRequest`), which is what the engine's observation holds
    under `request`. `None` for a wait or no request."""
    if not request or request.get("wait"):
        return None
    if request.get("teamPreview"):
        return {"type": "teamPreview", "maxChosenTeamSize": request.get("maxChosenTeamSize")}
    if request.get("forceSwitch"):
        return {"type": "switch", "forceSwitch": [bool(x) for x in request["forceSwitch"]]}
    return {
        "type": "move",
        "active": [
            {
                "moves": [{"id": m["id"], "target": m.get("target") or "", "disabled": bool(m.get("disabled"))}
                          for m in a["moves"]],
                "trapped": bool(a.get("trapped")),
                "maybeTrapped": bool(a.get("maybeTrapped")),
                "canMegaEvo": bool(a.get("canMegaEvo")),
            }
            for a in request["active"]
        ],
    }


class MirrorError(Exception):
    """The mirror can't follow the server's battle: an engine panic, a refused step, or a
    request that differs from the engine's. Either is an engine bug worth a report."""


class Mirror:
    """One server battle, replayed in a `ppk_py.Env` from the `|ppkmirror|` messages."""

    def __init__(self, start: dict):
        self.start = start
        self.env = ppk_py.Env(start["seed"], start["p1"]["team"], start["p2"]["team"])
        self.commits = self.checks = self.raw_commits = 0

    def commit(self, choices: dict) -> None:
        """The server committed these choices (`None` for a side that waited).

        `choices` holds the canonical strings Showdown's input log records, and under `raw` each
        side's input as Showdown accepted it. The canonical ones come first: they are what the
        fuzz verifies the engine on. A few can't be replayed, by Showdown either (Showdown
        turning an input into Struggle logs `move struggle`, which its parser refuses), so the
        raw inputs are the fallback."""
        p1, p2 = choices.get("p1"), choices.get("p2")
        raw = choices.get("raw") or {}
        raw1, raw2 = (raw.get("p1") if p1 else None), (raw.get("p2") if p2 else None)
        try:
            self.env.step(p1, p2)
        except Exception as e:  # ValueError for a refused choice, PanicException for a panic
            if (raw1 or p1, raw2 or p2) == (p1, p2) or "Panic" in type(e).__name__:
                raise MirrorError(f"the engine refused the server's choices p1={p1!r} p2={p2!r}: "
                                  f"{type(e).__name__}: {e}") from e
            try:
                self.env.step(raw1 or p1, raw2 or p2)
            except Exception as e2:
                raise MirrorError(f"the engine refused the server's choices p1={p1!r} p2={p2!r} "
                                  f"({type(e).__name__}: {e}) and the raw inputs p1={raw1!r} p2={raw2!r} "
                                  f"({type(e2).__name__}: {e2})") from e2
            self.raw_commits += 1
        self.commits += 1

    def check(self, side: int, request: dict) -> None:
        """Raises `MirrorError` unless the server's request for `side` is the engine's."""
        theirs = canonical_request(request)
        ours = self.env.observation(side)["request"]
        if theirs != ours:
            raise MirrorError(f"p{side + 1} request differs\n  server: {json.dumps(theirs)}\n"
                              f"  engine: {json.dumps(ours)}")
        self.checks += 1

    def record(self) -> dict:
        """The battle so far as an input log (`node harness/replay.mjs` in the engine replays it
        against Showdown)."""
        return self.env.record()


def parse_mirror_line(parts: list[str]) -> tuple[str, dict] | None:
    """`("start", data)` or `("choices", data)` for a split protocol line
    `["", "ppkmirror", kind, json...]`, else `None`."""
    if len(parts) < 4 or parts[1] != "ppkmirror":
        return None
    return parts[2], json.loads("|".join(parts[3:]))
