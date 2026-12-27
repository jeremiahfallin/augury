"""Mid-game starts (--midgame-frac): some training games restart at turn 4-9 of a game the same
slot played before, by replaying its moves. Off by default."""

from __future__ import annotations

import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from ppokemon_rl.actions import MOVE_REQUEST, REQUEST_STATE, TEAM_PREVIEW
from ppokemon_rl.agent import Agent
from ppokemon_rl.arena import Arena, Finished, PolicyPlayer, RandomPlayer
from ppokemon_rl.auxiliary import TURN
from ppokemon_rl.league import League
from ppokemon_rl.midgame import RARE_TURNS, START_TURNS, _resolve_rare_cond_ids, detect_rare_mask
from ppokemon_rl.ppo import Config, collect, make_arena, parse_args
from ppokemon_rl.teams import build_archetype_team_pool, build_species_overrides_list


class Random(RandomPlayer):
    """Random moves on the transformer's inputs, so the arena also tracks what's been revealed."""

    needs_structured = True


class FirstChoice(RandomPlayer):
    def act_vec(self, obs, flat_comps, offsets, slots):
        return np.zeros(len(slots), dtype=np.int32), {}


def _arena(path: str, frac: float = 0.4, n: int = 24, seed: int = 0, player=None) -> Arena:
    """`fused`: the engine starts each next game itself. `slices`: as gen 9 trains, with specialist
    teams and per-slot species changes, where the arena starts them."""
    rng = random.Random(seed)
    p = player or Random(random.Random(seed + 1))
    kw = {}
    if path == "slices":
        pool, slices, archs, species = build_archetype_team_pool(
            "vgc_mix", ["perishtrap"], rng, pool_size=48, archetype_pool_size=12, meta_frac=0.5)
        overrides = build_species_overrides_list(n, species, 0.5, rng, stat_sigma=0.3, type_prob=0.5)
        kw = {"team_pool": pool, "team_slices": slices, "team_archetypes": archs, "species_overrides": overrides}
    return Arena(n, lambda k: (p, p), rng, threads=2, cts=p.needs_structured, midgame_frac=frac, **kw)


def _view(arena: Arena, i: int):
    """Everything a network sees of battle `i`, both sides, plus the engine's full state."""
    s = arena._ensure_structured().slice_rows(np.array([2 * i, 2 * i + 1])) if arena._cts_all else None
    seen = [arena.obs[2 * i:2 * i + 2].tobytes()]
    if s is not None:
        seen += [getattr(s, f).tobytes() for f in ("field", "mon_ids", "mon_feats", "history", "extra")]
    a, _b, c = arena.offsets[2 * i:2 * i + 3]
    return tuple(seen), arena.rows[a:c].tobytes(), arena.venv.env(i).omniscient_state()


def _play(arena: Arena, rounds: int):
    """Yields (battle, positions its slot has seen) each time a restarted game reaches its start."""
    seen: list[list] = [[] for _ in range(arena.n)]
    for _ in range(rounds):
        before = arena.midgame.replaying.copy()
        for i in np.flatnonzero(~before):
            if (arena.obs[2 * i:2 * i + 2, REQUEST_STATE] == MOVE_REQUEST).all():
                seen[i].append(_view(arena, i))
        arena.round()
        for i in np.flatnonzero(~before & arena.midgame.replaying):  # just restarted: shows the new game
            now = [np.frombuffer(arena.venv.env(i).observation_array(s), dtype=np.float32) for s in (0, 1)]
            assert np.array_equal(arena.obs[2 * i:2 * i + 2], now)
        for i in np.flatnonzero(before & ~arena.midgame.replaying):
            yield int(i), seen[i]


@pytest.mark.parametrize("path", ["fused", "slices"])
def test_a_restarted_game_resumes_a_position_its_slot_played(path):
    arena = _arena(path)
    starts = 0
    restarted = set()
    for i, seen in _play(arena, 90):
        game = arena.venv.env(i).seed
        assert game not in restarted  # each game at most once
        restarted.add(game)
        assert (arena.obs[2 * i:2 * i + 2, REQUEST_STATE] == MOVE_REQUEST).all()
        lo, hi = RARE_TURNS if arena.midgame.midgame_rare[i] else START_TURNS
        assert lo <= arena.obs[2 * i, TURN] <= hi
        assert _view(arena, i) in seen
        starts += 1
    assert starts >= 20


def test_a_restarted_game_gets_new_luck():
    """Both players always take the first choice, so only luck can make the next position differ."""
    arena = _arena("fused", player=FirstChoice(random.Random(0)))
    after: dict[tuple, set] = {}
    last: list = [None] * arena.n
    for _ in range(150):
        live = np.flatnonzero(~arena.midgame.replaying)
        for i in range(arena.n):
            last[i] = arena.obs[2 * i].tobytes() if i in live and 2 <= arena.obs[2 * i, TURN] <= 12 else None
        _, finished = arena.round()
        ended = {f.battle for f in finished}
        for i in range(arena.n):
            if last[i] is not None and i not in ended:
                after.setdefault((i, last[i]), set()).add(arena.obs[2 * i].tobytes())
    assert sum(len(v) > 1 for v in after.values()) >= 5


def test_the_share_of_games_that_start_midgame():
    arena = _arena("fused", frac=0.25, n=64)
    finished = [f for _ in range(250) for f in arena.round()[1]]
    late = finished[len(finished) // 5:]  # the first games have nothing to restart from
    assert len(late) > 400
    assert 0.18 < np.mean([f.midgame for f in late]) < 0.32


def test_replayed_moves_are_not_decisions():
    """No player is asked during a replay, so the rollout only holds moves chosen now."""
    learner = PolicyPlayer(Agent(), "cpu")
    cfg = Config(device="cpu", amp=False, envs=16, rounds=60, threads=2, midgame_frac=0.5)
    arena = make_arena(cfg, learner, random.Random(0))
    asked = []
    act_vec = learner.act_vec
    learner.act_vec = lambda obs, comps, offsets, slots: (asked.append((slots.copy(), arena.midgame.replaying.copy())),
                                                           act_vec(obs, comps, offsets, slots))[1]
    roll, stats = collect(arena, learner, cfg)
    assert any(r.any() for _, r in asked)
    for slots, replaying in asked:
        assert not replaying[slots // 2].any()
    first = np.ones(len(roll), dtype=bool)
    first[[t for t in roll.next if t >= 0]] = False
    opening = np.stack(roll.obs)[first]
    preview = opening[:, REQUEST_STATE] == TEAM_PREVIEW
    midgame = (opening[:, REQUEST_STATE] == MOVE_REQUEST) & (opening[:, TURN] >= 2) & (opening[:, TURN] <= 12)
    assert (preview | midgame).all() and preview.any() and midgame.any()
    assert 0 < stats["midgame_share"] < 1
    assert 0.0 <= stats["midgame_rare_share"] <= 1.0


def test_games_started_midgame_do_not_count_as_results():
    """League win rates pick the opponents and train_win_rate is read as strength; a game that
    started ahead or behind says little about either."""
    learner = PolicyPlayer(Agent(), "cpu")
    league = League("cpu")
    snap = league.add(learner.agent, "u0")
    snap.in_play = 3

    def game(winner, turn, midgame):
        return Finished(0, (learner, snap), winner, "end", turn, (None, None), midgame=midgame)

    games = [game(0, 6, False), game(1, 12, True), game(1, 14, True)]
    arena = SimpleNamespace(round=lambda: ({}, games), field=None)
    with patch.object(league, "finish", wraps=league.finish) as finish:
        _, stats = collect(arena, learner, Config(device="cpu", rounds=1, midgame_frac=0.5))
    assert [c.args[1] for c in finish.call_args_list] == [1.0, None, None]
    assert snap.in_play == 0
    assert stats["train_win_rate"] == 1.0
    assert stats["mean_turns"] == 6
    assert stats["battles"] == 3 and stats["midgame_share"] == pytest.approx(2 / 3)


def test_specialists_only_restart_games_with_their_own_teams():
    rng = random.Random(5)
    plain, spec = Random(random.Random(1)), Random(random.Random(2))
    spec.archetype = "perishtrap"
    pool, slices, archs, _ = build_archetype_team_pool(
        "vgc_mix", ["perishtrap"], rng, pool_size=48, archetype_pool_size=12, meta_frac=0.5)
    arena = Arena(24, lambda k: ((plain, spec), (spec, plain), (plain, plain))[rng.randrange(3)], rng, threads=2,
                  cts=True, team_pool=pool, team_slices=slices, team_archetypes=archs, midgame_frac=0.5)
    piloted = 0
    for i, _ in _play(arena, 120):
        for side, p in enumerate(arena.players[i]):
            if p is spec:
                piloted += 1
                assert arena.slot_archetype(i, side) == "perishtrap"
                assert any(m["item"] == "Gengarite" for m in arena.venv.env(i).teams[side])
    assert piloted >= 5


def test_a_panicked_game_is_never_restarted(tmp_path):
    arena = _arena("fused", frac=0.5, n=4)
    for _ in range(8):
        arena.round()
    arena.midgame.saved[0].clear()
    arena.midgame.saved_rare[0].clear()
    arena.venv._arm_test_panic(0, "any", "test fault")
    arena.panic_log = tmp_path / "panics.jsonl"
    _, finished = arena.round()
    assert [f.reason for f in finished if f.battle == 0] == ["panic"]
    assert not arena.midgame.saved[0] and not arena.midgame.saved_rare[0]


def test_off_by_default():
    assert Config().midgame_frac == 0.0
    learner = PolicyPlayer(Agent(), "cpu")
    cfg = Config(device="cpu", amp=False, envs=4, rounds=20, threads=2)
    arena = make_arena(cfg, learner, random.Random(0))
    assert arena.midgame is None
    assert "midgame_share" not in collect(arena, learner, cfg)[1]


@pytest.mark.parametrize("argv, ok", [
    (["--midgame-frac", "0.15"], True),
    (["--midgame-frac", "0.15", "--opponent", "league"], True),
    (["--midgame-frac", "-0.1"], False),
    (["--midgame-frac", "0.6"], False),  # each restart needs a full game of its own
    (["--midgame-frac", "0.15", "--opponent", "random"], False),  # Rust's bot doesn't report its moves
    (["--midgame-frac", "0.15", "--no-fast-rng"], False),  # fuzz samples must replay from their first seed
])
def test_the_command_line_checks_the_setting(argv, ok, capsys):
    with patch.object(sys, "argv", ["ppk-train", *argv]):
        if ok:
            assert parse_args().midgame_frac == 0.15
        else:
            with pytest.raises(SystemExit):
                parse_args()
            assert "error: --midgame-frac" in capsys.readouterr().err


def test_only_training_arenas_can_start_midgame():
    p = RandomPlayer(random.Random(0))
    with pytest.raises(ValueError, match="midgame_frac"):
        Arena(4, lambda k: (p, p), random.Random(0), total=8, midgame_frac=0.2)
    with pytest.raises(ValueError, match="midgame_frac"):
        Arena(4, None, random.Random(0), builtin_opponent="random", learner=p, midgame_frac=0.2)


def test_detect_rare_mask_real_engine_states():
    """Verify Trick Room, Tailwind, Perish Song, >=+2 boost, and <=2-left endgame on real Engine obs."""
    import ppk_py

    tw_id, ps_id = _resolve_rare_cond_ids()
    assert tw_id is not None and ps_id is not None

    def _obs_pair(env: ppk_py.Env) -> np.ndarray:
        return np.stack([
            np.frombuffer(env.observation_array(0), dtype=np.float32).copy(),
            np.frombuffer(env.observation_array(1), dtype=np.float32).copy(),
        ])

    def _run_move(move_name: str, species: str = "Gengar") -> np.ndarray:
        t1 = [
            {"species": species, "ability": "Cursed Body", "item": "", "moves": [move_name, "Protect"], "level": 50},
            {"species": "Pikachu", "ability": "Static", "item": "", "moves": ["Protect"], "level": 50},
            {"species": "Garchomp", "ability": "Rough Skin", "item": "", "moves": ["Protect"], "level": 50},
            {"species": "Snorlax", "ability": "Immunity", "item": "", "moves": ["Protect"], "level": 50},
        ]
        t2 = [
            {"species": "Snorlax", "ability": "Immunity", "item": "", "moves": ["Protect"], "level": 50},
            {"species": "Garchomp", "ability": "Rough Skin", "item": "", "moves": ["Protect"], "level": 50},
            {"species": "Pikachu", "ability": "Static", "item": "", "moves": ["Protect"], "level": 50},
            {"species": "Incineroar", "ability": "Blaze", "item": "", "moves": ["Protect"], "level": 50},
        ]
        env = ppk_py.Env("fast,0000000000000001", t1, t2)
        env.step("team 1234", "team 1234")
        # Baseline turn 1 before any rare setup should NOT trigger.
        obs_t1 = _obs_pair(env)
        assert not detect_rare_mask(obs_t1, np.array([0]), tailwind_id=tw_id, perish_id=ps_id)[0]
        env.step("move 1, move 1", "move 1, move 1")
        return _obs_pair(env)

    # 1. Trick Room (pseudo-weather)
    obs_tr = _run_move("Trick Room", species="Gengar")
    assert detect_rare_mask(obs_tr, np.array([0]), tailwind_id=tw_id, perish_id=ps_id)[0]
    # 2. Tailwind (side condition ID)
    obs_tw = _run_move("Tailwind", species="Whimsicott")
    assert detect_rare_mask(obs_tw, np.array([0]), tailwind_id=tw_id, perish_id=ps_id)[0]
    assert not detect_rare_mask(obs_tw, np.array([0]), tailwind_id=None, perish_id=ps_id)[0]
    # 3. Perish Song (active volatile ID)
    obs_ps = _run_move("Perish Song", species="Gengar")
    assert detect_rare_mask(obs_ps, np.array([0]), tailwind_id=tw_id, perish_id=ps_id)[0]
    assert not detect_rare_mask(obs_ps, np.array([0]), tailwind_id=tw_id, perish_id=None)[0]
    # 4. >= +2 stat boost (Swords Dance)
    obs_sd = _run_move("Swords Dance", species="Garchomp")
    assert detect_rare_mask(obs_sd, np.array([0]), tailwind_id=tw_id, perish_id=ps_id)[0]
    # 5. Close endgame (pokemonLeft <= 2 on BOTH sides at turn >= 3, not blowouts or turn < 3)
    obs_eg = obs_tr.copy()
    obs_eg[:, 58] = 0.0  # clear Trick Room
    obs_eg[0, 92] = 2.0
    obs_eg[1, 92] = 4.0
    obs_eg[:, TURN] = 3.0
    assert not detect_rare_mask(obs_eg, np.array([0]), tailwind_id=tw_id, perish_id=ps_id)[0]
    obs_eg[1, 92] = 2.0
    obs_eg[:, TURN] = 2.0
    assert not detect_rare_mask(obs_eg, np.array([0]), tailwind_id=tw_id, perish_id=ps_id)[0]
    obs_eg[:, TURN] = 3.0
    assert detect_rare_mask(obs_eg, np.array([0]), tailwind_id=tw_id, perish_id=ps_id)[0]


def test_rare_buffer_and_lost_game_prioritization():
    """Rare/lost full games route into `saved_rare`, survive normal games, and set `midgame_rare`."""
    learner = PolicyPlayer(Agent(), "cpu")
    opp = RandomPlayer(random.Random(99))
    cfg = Config(device="cpu", amp=False, envs=16, rounds=80, threads=2, midgame_frac=0.4, midgame_rare_frac=0.9)
    rng = random.Random(7)
    arena = Arena(
        cfg.envs,
        lambda k: (learner, opp) if k % 2 == 0 else (opp, learner),
        rng,
        threads=2,
        learner=learner,
        midgame_frac=cfg.midgame_frac,
        midgame_rare_frac=cfg.midgame_rare_frac,
    )
    _, stats = collect(arena, learner, cfg)
    assert stats["midgame_share"] > 0.0
    assert stats["midgame_rare_share"] > 0.5

    # Setting --midgame-rare-frac 0.0 disables rare buffering and omits `midgame_rare_share`.
    cfg0 = Config(device="cpu", amp=False, envs=8, rounds=40, threads=2, midgame_frac=0.4, midgame_rare_frac=0.0)
    arena0 = make_arena(cfg0, learner, random.Random(3))
    _, stats0 = collect(arena0, learner, cfg0)
    assert "midgame_rare_share" not in stats0
    assert all(len(q) == 0 for q in arena0.midgame.saved_rare)

    for bad in (["--midgame-rare-frac", "-0.1"], ["--midgame-rare-frac", "1.1"]):
        with patch.object(sys, "argv", ["ppk-train", "--midgame-frac", "0.15", *bad]), pytest.raises(SystemExit):
            parse_args()
