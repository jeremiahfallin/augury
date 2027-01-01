"""Play a trained agent against built-in Rust baselines or another checkpoint.

    uv run ppk-eval runs/<run>/latest.pt                          # vs random
    uv run ppk-eval runs/<run>/latest.pt all                      # vs random, maxbp, heuristic
    uv run ppk-eval runs/<run>/latest.pt heuristic --teams meta   # on Reg M-C tournament teams
    uv run ppk-eval runs/<run>/latest.pt runs/<other>/latest.pt   # vs another checkpoint

Each matchup `(T1, T2)` is played twice by default (`--paired`) with teams and `p1`/`p2` seats
swapped so both bots play both sides of every team matchup. Draws (ties, battles past the
decision limit, engine panics) count half.
"""

import argparse
import json
import math
import random
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import ppk_py
import torch

from .agent import load_agent
from .arena import (
    Arena,
    Player,
    PolicyPlayer,
    merge_match_results,
    normalize_builtin_opponent,
    split_paired_battles,
    strip_cli_flags,
    summarize_match,
)
from .bring_value import load_bring_model
from .cts_belief import load_belief_model
from .engine import engine_commit, random_seed
from .features import check_engine
from .move_style import MoveStyleCounter, format_style_table
from .samples import SampleWriter
from .search import MatrixSearcher, SearchConfig, eval_search_match
from .teams import build_species_overrides_list, build_team_pool
from .transformer import frozen_inference_tables

ALL_BASELINES = ("random", "max_base_power", "simple_heuristics")
DEFAULT_SEARCH_WORKERS = 4


def _pack_asymmetric_pools(
    team_pool: ppk_py.TeamPool | None,
    opp_team_pool: ppk_py.TeamPool | None,
    battles: int,
    rng: random.Random,
) -> tuple[ppk_py.TeamPool, dict[str | None, tuple[int, int]]]:
    n_rand = max(64, battles)
    teams_a = (
        [team_pool.team(i) for i in range(len(team_pool))]
        if team_pool is not None
        else [ppk_py.random_team(random_seed(rng), fast=True) for _ in range(n_rand)]
    )
    teams_b = (
        [opp_team_pool.team(i) for i in range(len(opp_team_pool))]
        if opp_team_pool is not None
        else [ppk_py.random_team(random_seed(rng), fast=True) for _ in range(n_rand)]
    )
    combined = ppk_py.TeamPool(teams_a + teams_b)
    slices: dict[str | None, tuple[int, int]] = {
        "a": (0, len(teams_a)),
        "b": (len(teams_a), len(teams_a) + len(teams_b)),
        None: (len(teams_a), len(teams_a) + len(teams_b)),
    }
    return combined, slices


def play_match(
    a: Player,
    b: Player | str,
    battles: int,
    rng: random.Random,
    envs: int = 128,
    max_decisions: int = 400,
    *,
    team_pool: ppk_py.TeamPool | None = None,
    opp_team_pool: ppk_py.TeamPool | None = None,
    species_overrides: list[dict | None] | None = None,
    threads: int | None = None,
    fast_rng: bool = True,
    samples: SampleWriter | None = None,
    paired: bool = True,
    cts: bool = False,
    opp_cts: bool | None = None,
    track_style: bool = False,
) -> dict:
    """`a` against `b` (a `Player` or a built-in Rust policy name: `random`, `max_base_power`,
    `simple_heuristics`) over `battles` battles; returns `a`'s results.

    When `paired=True` (default), each team matchup `(T1, T2)` is played twice with bots and
    `p1`/`p2` seats swapped so unbalanced team matchups cancel out. When `opp_team_pool` is
    provided, `a` always draws from `team_pool` and `b` always draws from `opp_team_pool`
    (with `p1`/`p2` seats still swapped across paired legs).
    When `cts=True`, `a` plays under strict Closed Team Sheet masking (`opp_cts` defaults to
    `cts`; set `opp_cts=False` to benchmark CTS `a` against full-OTS `b`).
    """
    if battles <= 0:
        return summarize_match(0, 0, 0, 0, paired=paired)
    builtin = normalize_builtin_opponent(b) if isinstance(b, str) else None
    b_cts = cts if opp_cts is None else bool(opp_cts)
    n = min(envs, max(1, (battles + 1) // 2) if (paired and builtin is not None) else battles)
    so = (
        species_overrides[:n]
        if isinstance(species_overrides, list) and len(species_overrides) > n
        else species_overrides
    )
    asymmetric = opp_team_pool is not None
    arena_pool = team_pool
    arena_slices: dict[str | None, tuple[int, int]] | None = None
    if asymmetric:
        arena_pool, arena_slices = _pack_asymmetric_pools(team_pool, opp_team_pool, battles, rng)

    if builtin is not None:
        arena = Arena(
            n, None, rng, max_decisions, total=battles, samples=samples,
            team_pool=arena_pool, species_overrides=so,
            builtin_opponent=builtin, learner=a,
            threads=threads, fast_rng=fast_rng, paired_matchups=paired,
            cts=cts,
            team_slices=arena_slices,
            paired_asymmetric=bool(asymmetric and paired),
            builtin_archetype="b" if asymmetric else None,
            player_archetypes={a: "a"} if asymmetric else None,
        )
    else:
        assert not isinstance(b, str), f"unknown opponent {b!r}"
        cts_all = bool(cts and b_cts)
        cts_players = None if cts_all else (({a} if cts else set()) | ({b} if b_cts else set()))
        arena = Arena(
            n, lambda k: (a, b) if k % 2 == 0 else (b, a), rng, max_decisions,
            total=battles, samples=samples, team_pool=arena_pool,
            species_overrides=so,
            threads=threads, fast_rng=fast_rng, paired_matchups=paired,
            cts=cts_all, cts_players=cts_players or None,
            team_slices=arena_slices,
            paired_asymmetric=bool(asymmetric and paired),
            player_archetypes={a: "a", b: "b"} if asymmetric else None,
        )
    wins = losses = draws = panics = 0
    pair_scores: dict[int, list[float]] = {}
    style_a = MoveStyleCounter() if track_style else None
    style_b = MoveStyleCounter() if (track_style and builtin is None) else None
    with ExitStack() as stack:
        if isinstance(a, PolicyPlayer):
            stack.enter_context(frozen_inference_tables(a.agent, amp=a.amp))
        if isinstance(b, PolicyPlayer):
            stack.enter_context(frozen_inference_tables(b.agent, amp=b.amp))
        while arena.running:
            acted, finished = arena.round()
            if style_a is not None and a in acted:
                style_a.record_round_decisions(acted[a])
            if style_b is not None and not isinstance(b, str) and b in acted:
                style_b.record_round_decisions(acted[b])
            for f in finished:
                if f.reason == "panic":
                    panics += 1
                a_side = 0 if f.players[0] is a else 1
                if f.winner is None:
                    draws += 1
                    score = 0.5
                elif f.winner == a_side:
                    wins += 1
                    score = 1.0
                else:
                    losses += 1
                    score = 0.0
                if paired and f.pair_id is not None:
                    pair_scores.setdefault(f.pair_id, []).append(score)
    out = summarize_match(wins, losses, draws, panics, pair_scores if paired else None, paired=paired)
    if style_a is not None and style_a.turns > 0:
        out["move_style"] = (
            {"ours": style_a.to_dict(), "opponent": style_b.to_dict()}
            if style_b is not None and style_b.turns > 0
            else {"ours": style_a.to_dict()}
        )
    return out


def _format_result(label: str, r: dict, secs: float) -> str:
    p = r["win_rate"]
    ci = r["ci95"] if "ci95" in r else 1.96 * math.sqrt(p * (1 - p) / max(r["battles"], 1))
    pair_info = (
        f" [pairs {r['pair_wins']}W-{r['pair_splits']}S-{r['pair_losses']}L]"
        if r.get("pairs") else ""
    )
    extra = f", {r['panics']} panics" if r["panics"] else ""
    return (f"{label}: {r['wins']}W-{r['losses']}L-{r['draws']}D in {r['battles']} battles: "
            f"{p:.1%} +/- {ci:.1%}{pair_info}{extra} ({secs:.1f}s)")


def _stream_prefixed(pipe, prefix: str) -> None:
    try:
        for line in pipe:
            print(f"{prefix} {line}", end="", flush=True)
    finally:
        pipe.close()


def _run_parallel_search_eval(args: argparse.Namespace, shards: list[int], raw_argv: list[str]) -> None:
    base_argv = strip_cli_flags(
        raw_argv,
        {"--workers", "--battles", "--seed", "--threads", "--_worker-json"},
    )
    per_worker_threads = args.threads or max(2, 16 // len(shards))
    print(
        f"Launching {len(shards)} parallel search eval workers for {sum(shards)} battles "
        f"({shards}, {per_worker_threads} threads/worker)...",
        flush=True,
    )
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ppk-eval-workers-") as tmpdir:
        tmp_path = Path(tmpdir)
        procs: list[subprocess.Popen] = []
        threads: list[threading.Thread] = []
        out_files: list[Path] = []
        try:
            for i, shard_battles in enumerate(shards):
                w_idx = i + 1
                w_json = tmp_path / f"w{w_idx}.json"
                cmd = [
                    sys.executable, "-m", "ppokemon_rl.evaluate",
                    *base_argv,
                    "--workers", "1",
                    "--battles", str(shard_battles),
                    "--seed", str(args.seed + i * 1000),
                    "--threads", str(per_worker_threads),
                    "--_worker-json", str(w_json),
                ]
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                procs.append(proc)
                out_files.append(w_json)
                th = threading.Thread(target=_stream_prefixed, args=(proc.stdout, f"[w{w_idx}]"), daemon=True)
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

        wall_s = time.perf_counter() - t0
        payloads: list[dict] = []
        failed_workers: list[tuple[int, int]] = []
        for idx, (rc, fp) in enumerate(zip(rcs, out_files), start=1):
            if rc != 0 or not fp.is_file():
                print(f"ERROR: search eval worker {idx} exited with code {rc}", file=sys.stderr, flush=True)
                failed_workers.append((idx, rc))
                continue
            payloads.append(json.loads(fp.read_text(encoding="utf-8")))
        if failed_workers or not payloads:
            raise SystemExit(1)

        tag = payloads[0]["tag"]
        labels = [entry["label"] for entry in payloads[0]["results"]]
        for label in labels:
            per_worker = [
                entry["result"]
                for p in payloads
                for entry in p["results"]
                if entry["label"] == label
            ]
            merged = merge_match_results(per_worker, wall_seconds=wall_s)
            print(
                _format_result(f"{args.checkpoint}[{tag}] vs {label} ({args.teams})", merged, wall_s)
                + f"  [{merged['avg_ms_per_decision']:.1f} ms/dec, {merged['avg_leaves_per_decision']:.0f} leaves, "
                + f"{len(payloads)} workers]",
                flush=True,
            )
            ms = merged.get("move_style")
            if args.style and isinstance(ms, dict) and ms.get("ours"):
                ours_lbl = Path(args.checkpoint).parent.name or args.checkpoint
                opp_lbl = Path(label).parent.name if Path(label).is_file() else label
                tbl = format_style_table(ms["ours"], ms.get("opponent"), ours_label=ours_lbl, opp_label=opp_lbl)
                if tbl:
                    print(tbl, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("opponent", nargs="?", default="all",
                    help="'all', 'random', 'maxbp'/'max_base_power', 'heuristic'/'simple_heuristics', "
                         "or another checkpoint path")
    ap.add_argument("--battles", type=int, default=1000)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel worker processes for --search eval (0 = auto: 4 when --search and battles >= 40, else 1)")
    ap.add_argument("--threads", type=int, default=0, help="Rust VecEnv threads (0 = auto)")
    ap.add_argument("--teams", default="random", help="'random', 'meta', 'mix', 'vgc', 'vgc:<archetype>', 'vgc_mix', or a JSON team pool path")
    ap.add_argument("--opp-teams", default="", help="optional separate team pool spec for the opponent side (asymmetric archetype eval)")
    ap.add_argument("--meta-frac", type=float, default=0.7, help="meta fraction when --teams mix")
    ap.add_argument("--mutate-frac", type=float, default=0.0, help="fraction of teams with Nessie set mutations (e.g. 1.0 for unseen set stress test)")
    ap.add_argument("--mutate-swap-prob", type=float, default=0.08, help="per-mon item/ability/move swap prob when --mutate-frac > 0")
    ap.add_argument("--r05", action=argparse.BooleanOptionalAction, default=False,
                    help="also apply R05 species baseStat/type mutations to --envs slots (requires --mutate-frac > 0)")
    ap.add_argument("--paired", action=argparse.BooleanOptionalAction, default=True,
                    help="swap teams and seats across paired battles so both sides play each matchup")
    ap.add_argument("--greedy", action="store_true", help="take the most likely choice instead of sampling")
    ap.add_argument("--loops", type=int, default=0, help="override recurrent loops for LoopedEntityTransformer (0 = checkpoint default)")
    ap.add_argument("--cts", action=argparse.BooleanOptionalAction, default=None,
                    help="Closed Team Sheet mode (default: auto-enable if checkpoint was trained with --cts)")
    ap.add_argument("--opp-cts", action=argparse.BooleanOptionalAction, default=None,
                    help="whether a checkpoint opponent also plays under CTS (default: same as --cts)")
    ap.add_argument("--cts-prior", default="meta",
                    help="CTS world-sampling prior: 'meta' (Reg M-C pool), 'none' (zero sheet prior for unseen formats like Reg M-D), or a JSON pool path")
    ap.add_argument("--search-cts-temp", type=float, default=1.0, help="temperature for neural CTS world sampling")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="BF16 mixed precision on CUDA")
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
                    help="non-terminal ply-1 outcomes averaged per refined depth-2 cell (0 = all, 1 = first only)")
    ap.add_argument("--search-preview", action=argparse.BooleanOptionalAction, default=False, help="also search Team Preview")
    ap.add_argument("--search-preview-temp", type=float, default=-1.0,
                    help="Team Preview policy temperature when --search is active without --search-preview (<0=legacy, 0=greedy argmax, >0=sharpened)")
    ap.add_argument("--search-value-ckpt", default="", help="optional separate checkpoint for search leaf V_hat")
    ap.add_argument("--search-belief-ckpt", default="", help="optional Ataraxos autoregressive CTSBeliefTransformer checkpoint for CTS world sampling")
    ap.add_argument("--bring-ckpt", default="", help="optional dedicated CTS BringValueTransformer checkpoint for Team Preview")
    ap.add_argument("--bring-mode", choices=("marginal", "nash"), default="marginal", help="Team Preview selection mode for --bring-ckpt")
    ap.add_argument("--bring-temp", type=float, default=0.25, help="z-scored Boltzmann temperature for --bring-ckpt (0 = argmax)")
    ap.add_argument("--opp-bring-ckpt", default="", help="optional BringValueTransformer checkpoint for a checkpoint opponent")
    ap.add_argument("--opp-bring-mode", choices=("marginal", "nash"), default="marginal")
    ap.add_argument("--opp-bring-temp", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--style", action=argparse.BooleanOptionalAction, default=True,
                    help="compute and print move-style breakdown (attack/protect/boost/support/switch)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--_worker-json", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.search and (args.opp_teams or args.r05):
        bad = [f for f, on in (("--opp-teams", bool(args.opp_teams)), ("--r05", bool(args.r05))) if on]
        ap.error(f"{' and '.join(bad)} not supported with --search")
    if args.search:
        n_workers = args.workers if args.workers > 0 else (DEFAULT_SEARCH_WORKERS if args.battles >= 40 else 1)
        shards = split_paired_battles(args.battles, n_workers, paired=args.paired)
        if len(shards) > 1:
            _run_parallel_search_eval(args, shards, sys.argv[1:])
            return
    check_engine()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)  # the policy's sampling; torch's default seed differs every run

    agent, info = load_agent(args.checkpoint, args.device)
    use_cts = bool(getattr(agent, "cts", False)) if args.cts is None else bool(args.cts)
    use_opp_cts = use_cts if args.opp_cts is None else bool(args.opp_cts)
    cts_note = f" | mode={'CTS' if use_cts else 'OTS'} vs {'CTS' if use_opp_cts else 'OTS'}" if (use_cts or use_opp_cts) else ""
    print(f"Engine now {engine_commit()}; {args.checkpoint} was trained on {info.get('engine_commit')}{cts_note}")
    team_pool, pool_species = build_team_pool(
        args.teams, rng, mutate_frac=args.mutate_frac, meta_frac=args.meta_frac,
        swap_prob=args.mutate_swap_prob,
    )
    opp_team_pool = None
    if args.opp_teams:
        opp_team_pool, opp_species = build_team_pool(
            args.opp_teams, random.Random(args.seed + 31337),
            mutate_frac=args.mutate_frac, meta_frac=args.meta_frac,
            swap_prob=args.mutate_swap_prob,
        )
        if opp_team_pool is None:
            # Explicit `--opp-teams random` when `--teams` is non-random: materialize so asymmetric mode triggers.
            opp_team_pool = ppk_py.TeamPool([
                ppk_py.random_team(random_seed(random.Random(args.seed + 31337 + k)), fast=True)
                for k in range(max(64, args.battles))
            ])
        pool_species |= opp_species
    teams_label = f"{args.teams} vs {args.opp_teams}" if args.opp_teams else args.teams
    species_overrides = None
    if args.r05 and args.mutate_frac > 0 and pool_species:
        species_overrides = build_species_overrides_list(args.envs, pool_species, args.mutate_frac, rng)

    bring_model = load_bring_model(args.bring_ckpt, args.device)[0] if args.bring_ckpt else None
    if bring_model is not None:
        print(f"[bring] CTS BringValueTransformer active (mode={args.bring_mode}, temp={args.bring_temp}, ckpt={args.bring_ckpt})", flush=True)

    if args.opponent == "all":
        targets = [(name, name) for name in ALL_BASELINES]
    elif (builtin := normalize_builtin_opponent(args.opponent)) is not None:
        targets = [(builtin, builtin)]
    else:
        opp_bring = load_bring_model(args.opp_bring_ckpt, args.device)[0] if args.opp_bring_ckpt else None
        opp = PolicyPlayer(
            load_agent(args.opponent, args.device)[0], args.device, args.greedy, amp=args.amp,
            bring_model=opp_bring, bring_mode=args.opp_bring_mode, bring_temp=args.opp_bring_temp,
            bring_rng=random.Random(args.seed + 999),
        )
        targets = [(args.opponent, opp)]

    if args.search:
        scfg = SearchConfig(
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
            threads=args.threads or 8,
            loops=args.loops or None,
            amp=args.amp,
            cts=use_cts,
            cts_belief_temp=args.search_cts_temp,
            cts_prior=args.cts_prior,
        )
        val_agent = load_agent(args.search_value_ckpt, args.device)[0] if args.search_value_ckpt else None
        belief_model = load_belief_model(args.search_belief_ckpt, args.device)[0] if args.search_belief_ckpt else None
        searcher = MatrixSearcher(
            agent, args.device, scfg, rng=random.Random(args.seed + 777),
            value_agent=val_agent, belief_model=belief_model, bring_model=bring_model,
        )
        if belief_model is not None:
            print(f"[search] Ataraxos autoregressive CTS belief model active ({args.search_belief_ckpt})", flush=True)
        if searcher.value_world_stats:
            print(f"[search] V_world belief-conditioned leaf critic active ({args.search_value_ckpt})", flush=True)
        tag = "search+CTS" if use_cts else "search"
        worker_entries: list[dict] = []
        for label, opp in targets:
            t0 = time.perf_counter()
            match_rng = random.Random(f"{args.seed}-{label}")
            r = eval_search_match(
                searcher, opp, args.battles, match_rng,
                team_pool=team_pool, paired=args.paired, opp_cts=use_opp_cts,
                verbose=True, return_pair_means=bool(args._worker_json),
                track_style=args.style,
            )
            worker_entries.append({"label": label, "result": r})
            print(_format_result(f"{args.checkpoint}[{tag}] vs {label} ({args.teams})", r, time.perf_counter() - t0)
                  + f"  [{r['avg_ms_per_decision']:.1f} ms/dec, {r['avg_leaves_per_decision']:.0f} leaves]")
            if not args._worker_json and args.style and isinstance(r.get("move_style"), dict) and r["move_style"].get("ours"):
                ours_lbl = Path(args.checkpoint).parent.name or args.checkpoint
                opp_lbl = Path(label).parent.name if Path(label).is_file() else label
                tbl = format_style_table(
                    r["move_style"]["ours"], r["move_style"].get("opponent"),
                    ours_label=ours_lbl, opp_label=opp_lbl,
                )
                if tbl:
                    print(tbl)
        if args._worker_json:
            Path(args._worker_json).write_text(
                json.dumps({"tag": tag, "results": worker_entries}),
                encoding="utf-8",
            )
        return

    player = PolicyPlayer(
        agent, args.device, args.greedy, amp=args.amp, loops=args.loops or None,
        bring_model=bring_model, bring_mode=args.bring_mode, bring_temp=args.bring_temp,
        bring_rng=random.Random(args.seed + 555),
    )
    for label, opp in targets:
        t0 = time.perf_counter()
        match_rng = random.Random(f"{args.seed}-{label}")
        r = play_match(player, opp, args.battles, match_rng, envs=args.envs,
                       team_pool=team_pool, opp_team_pool=opp_team_pool,
                       species_overrides=species_overrides,
                       threads=args.threads, paired=args.paired,
                       cts=use_cts, opp_cts=use_opp_cts, track_style=args.style)
        tag = "[CTS]" if use_cts else ""
        print(_format_result(f"{args.checkpoint}{tag} vs {label} ({teams_label})", r, time.perf_counter() - t0))
        if args.style and isinstance(r.get("move_style"), dict) and r["move_style"].get("ours"):
            ours_lbl = Path(args.checkpoint).parent.name or args.checkpoint
            opp_lbl = Path(label).parent.name if Path(label).is_file() else label
            tbl = format_style_table(
                r["move_style"]["ours"], r["move_style"].get("opponent"),
                ours_label=ours_lbl, opp_label=opp_lbl,
            )
            if tbl:
                print(tbl)


if __name__ == "__main__":
    main()
