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

import json
import re

import ppk_py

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
    can't use them (poke-env never retries a refused challenge, so the run stalls). Battle Bond
    Greninja: the validator turns it into Greninja-Bond (sim/team-validator.ts), which this
    format doesn't have. About 1 team in 125 from `random_team`."""
    return any(pack_name(s["species"]).lower() == "greninja" and pack_name(s["ability"]).lower() == "battlebond"
               for s in team)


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
