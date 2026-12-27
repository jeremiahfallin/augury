"""Species "lying test" (MildThings / Nessie diagnostic): measure species-ID memorization.

Swaps ONLY the species ID in observations while keeping all live stats, R05 base stats,
typing, abilities, items, moves, HP, boosts, and battle history fixed, then measures:

- Mean & P95 absolute value shift (`|Δvalue|`) and win-probability **logit shift** (`|Δlogit|`,
  directly comparable to MildThings' ~0.05-logit finding on Farigiraf → Oranguru).
- Policy KL divergence `KL(π_orig || π_lied)` and top-1 action flip rate.
- Separate breakdowns for **own-only**, **foe-only**, and **both-sides** species swaps, plus
  a **zeroed-species** probe (`hide_species=True` on Transformers).

Usage:
    uv run ppk-lying-test runs/<run>/latest.pt
    uv run ppk-lying-test runs/<run>/latest.pt --teams regmd --positions 256 --cts
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any

import numpy as np
import ppk_py
import torch

from .actions import encode_env_actions
from .agent import choice_logits, load_agent, pad_choices
from .cts import SingleEnvCTSTracker
from .engine import random_seed
from .features import (
    FOE_BASE,
    FOE_STRIDE,
    NO_ID,
    OWN_BASE,
    OWN_STRIDE,
    R07_FOE_BASE,
    R07_FOE_STRIDE,
    TEAM_SIZE,
)
from .structured import MON_KNOWN_COL, StructuredObs, observe_env_structured
from .teams import build_team_pool


def _val_to_logit(v: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Convert scalar value in `[-1, 1]` to win-probability log-odds `log(p / (1 - p))`."""
    p = np.clip((v + 1.0) * 0.5, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _swap_species_structured(
    obs: StructuredObs,
    rng: np.random.Generator,
    *,
    mode: str = "both",
) -> StructuredObs:
    """Return a copy of `obs` with species IDs (`mon_ids[..., 0]`) replaced by random other
    valid species IDs while keeping every other tensor (stats, R05 base stats, types, items,
    abilities, moves, HP, boosts) identical."""
    ids = obs.mon_ids.copy()
    n_sp = int(ppk_py.SPECIES_VOCAB)
    row_slice = slice(0, 6) if mode == "own" else (slice(6, 12) if mode == "foe" else slice(0, 12))
    sp = ids[:, row_slice, 0]
    known = obs.mon_feats[:, row_slice, MON_KNOWN_COL] > 0.5
    mask = known & (sp > 0)
    if mask.any() and n_sp > 2:
        # Pick random species in [1, n_sp - 1] strictly different from the current species ID.
        offsets = rng.integers(1, n_sp - 1, size=sp.shape, dtype=np.int32)
        swapped = ((sp - 1 + offsets) % (n_sp - 1)) + 1
        ids[:, row_slice, 0] = np.where(mask, swapped, sp)
    hist = obs.history.copy()
    if n_sp > 2:
        # Also swap Mega Evolution species IDs in history[..., 4] (`kind == 4`) for affected rows.
        h_mega = (hist[..., 0] == 4) & (hist[..., 4] > 0)
        if mode == "own":
            h_mega &= (hist[..., 2] >= 0) & (hist[..., 2] < 6)
        elif mode == "foe":
            h_mega &= (hist[..., 2] >= 6) & (hist[..., 2] < 12)
        if h_mega.any():
            h_sp = hist[..., 4]
            h_off = rng.integers(1, n_sp - 1, size=h_sp.shape, dtype=np.int32)
            h_sw = ((h_sp - 1 + h_off) % (n_sp - 1)) + 1
            hist[..., 4] = np.where(h_mega, h_sw, h_sp)
    return StructuredObs(obs.field, ids, obs.mon_feats, hist, obs.extra)


def _swap_species_flat(
    flat: np.ndarray,
    rng: np.random.Generator,
    *,
    mode: str = "both",
) -> np.ndarray:
    """Return a copy of flat v2 `obs` with species-ID columns replaced by random other IDs."""
    out = flat.copy()
    n_sp = int(ppk_py.SPECIES_VOCAB)
    if n_sp <= 2:
        return out
    b = out.shape[0]
    if mode in ("own", "both"):
        for j in range(TEAM_SIZE):
            c_sp = OWN_BASE + j * OWN_STRIDE + 1
            c_base = OWN_BASE + j * OWN_STRIDE + 2
            cur = out[:, c_sp]
            valid = (cur >= 0.0) & (cur < NO_ID - 0.5)
            if valid.any():
                off = rng.integers(1, n_sp - 1, size=b)
                new_id = ((cur.astype(np.int64) + off) % (n_sp - 1)).astype(np.float32)
                out[:, c_sp] = np.where(valid, new_id, cur)
                out[:, c_base] = np.where(valid, new_id, out[:, c_base])
    if mode in ("foe", "both"):
        for j in range(TEAM_SIZE):
            c_ots = FOE_BASE + j * FOE_STRIDE + 18
            c_r07 = R07_FOE_BASE + j * R07_FOE_STRIDE + 3
            cur_ots = out[:, c_ots]
            valid_ots = (cur_ots >= 0.0) & (cur_ots < NO_ID - 0.5)
            cur_r07 = out[:, c_r07]
            valid_r07 = cur_r07 > 0.5
            off = rng.integers(1, n_sp - 1, size=b)
            if valid_ots.any():
                new_ots = ((cur_ots.astype(np.int64) + off) % (n_sp - 1)).astype(np.float32)
                out[:, c_ots] = np.where(valid_ots, new_ots, cur_ots)
            if valid_r07.any():
                new_r07 = (((cur_r07.astype(np.int64) - 1 + off) % (n_sp - 1)) + 1).astype(np.float32)
                out[:, c_r07] = np.where(valid_r07, new_r07, cur_r07)
    return out


@torch.no_grad()
def _eval_batch(
    agent: torch.nn.Module,
    obs_in: StructuredObs | np.ndarray,
    comps_t: torch.Tensor,
    n_t: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(values [B], log_probs [B, max_L])` on CPU float64."""
    if isinstance(obs_in, StructuredObs):
        x: Any = obs_in.to(device)
    else:
        x = torch.from_numpy(obs_in).to(device)
    logits, values, pair = agent(x)
    scores = choice_logits(logits.float(), comps_t, n_t, pair.float(), agent.pair_emb)
    logp = torch.log_softmax(scores, dim=-1)
    return values.float().cpu().numpy().astype(np.float64), logp.cpu().numpy().astype(np.float64)


def _compare_outputs(
    v_orig: np.ndarray,
    lp_orig: np.ndarray,
    v_lied: np.ndarray,
    lp_lied: np.ndarray,
) -> dict[str, float]:
    dv = np.abs(v_lied - v_orig)
    dlogit = np.abs(_val_to_logit(v_lied) - _val_to_logit(v_orig))
    finite = np.isfinite(lp_orig) & np.isfinite(lp_lied)
    lp_o_safe = np.where(finite, lp_orig, 0.0)
    lp_l_safe = np.where(finite, lp_lied, 0.0)
    p_orig = np.where(finite, np.exp(np.where(finite, lp_orig, -1e9)), 0.0)
    kl = np.sum(np.where(finite, p_orig * (lp_o_safe - lp_l_safe), 0.0), axis=-1)
    kl = np.maximum(kl, 0.0)
    top_orig = np.argmax(np.where(np.isfinite(lp_orig), lp_orig, -1e9), axis=-1)
    top_lied = np.argmax(np.where(np.isfinite(lp_lied), lp_lied, -1e9), axis=-1)
    flip_rate = float(np.mean(top_orig != top_lied))
    return {
        "n": int(len(v_orig)),
        "mean_abs_dval": float(np.mean(dv)),
        "p95_abs_dval": float(np.percentile(dv, 95)),
        "max_abs_dval": float(np.max(dv)),
        "mean_abs_dlogit": float(np.mean(dlogit)),
        "p95_abs_dlogit": float(np.percentile(dlogit, 95)),
        "mean_policy_kl": float(np.mean(kl)),
        "p95_policy_kl": float(np.percentile(kl, 95)),
        "top1_flip_rate": flip_rate,
    }


def collect_probe_positions(
    agent: torch.nn.Module,
    *,
    n_positions: int = 256,
    teams: str = "random",
    cts: bool = False,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[StructuredObs | None, np.ndarray, list[np.ndarray]]:
    """Play quick self-play battles and sample diverse non-preview battle decisions."""
    rng = random.Random(seed)
    dev = torch.device(device)
    needs_struct = bool(getattr(agent, "needs_structured", False))
    pool, _ = build_team_pool(teams, rng, pool_size=64) if teams != "random" else (None, None)

    struct_rows: list[StructuredObs] = []
    flat_rows: list[np.ndarray] = []
    comps_rows: list[np.ndarray] = []

    battle_idx = 0
    while len(flat_rows) < n_positions and battle_idx < n_positions * 4:
        battle_idx += 1
        if pool is not None:
            t1 = pool.team(rng.randrange(len(pool)))
            t2 = pool.team(rng.randrange(len(pool)))
        else:
            t1 = ppk_py.random_team(random_seed(rng), fast=True)
            t2 = ppk_py.random_team(random_seed(rng), fast=True)
        env = ppk_py.Env(random_seed(rng), t1, t2)
        trackers = [SingleEnvCTSTracker(), SingleEnvCTSTracker()] if cts else None

        steps = 0
        while not env.done and steps < 60 and len(flat_rows) < n_positions:
            steps += 1
            acts: list[int | None] = [None, None]
            for s in (0, 1):
                ch = env.legal_choices(s)
                if not ch:
                    continue
                f_obs = np.frombuffer(env.observation_array(s), dtype=np.float32).copy()
                comps = encode_env_actions(env, s, f_obs)
                s_obs = None
                if needs_struct:
                    if trackers is not None:
                        s_obs = trackers[s].observe(env, s, f_obs)
                    else:
                        s_obs = observe_env_structured(env, s, f_obs)
                if env.request_state(s) == "move" and len(ch) > 1 and rng.random() < 0.35:
                    flat_rows.append(f_obs)
                    comps_rows.append(comps)
                    if s_obs is not None:
                        struct_rows.append(s_obs)
                # Step with the agent's own policy so probe states are on-distribution
                c_np, n_np = pad_choices([comps])
                c_t = torch.from_numpy(c_np).to(dev)
                n_t = torch.from_numpy(n_np).to(dev)
                with torch.no_grad():
                    x = StructuredObs.stack([s_obs]).to(dev) if s_obs is not None else torch.from_numpy(f_obs[None]).to(dev)
                    lg, _, pr = agent(x)
                    sc = choice_logits(lg.float(), c_t, n_t, pr.float(), agent.pair_emb)
                    probs = torch.softmax(sc[0, : len(ch)], dim=-1).cpu().numpy()
                acts[s] = int(rng.choices(range(len(ch)), weights=probs, k=1)[0])
            env.step_actions(acts[0], acts[1])

    if not flat_rows:
        raise RuntimeError(
            f"collect_probe_positions collected 0 move positions (requested n_positions={n_positions})"
        )
    flat_arr = np.stack(flat_rows, axis=0)
    struct_arr = StructuredObs.stack(struct_rows) if struct_rows else None
    return struct_arr, flat_arr, comps_rows


def run_lying_test(
    agent: torch.nn.Module,
    *,
    n_positions: int = 256,
    teams: str = "random",
    cts: bool | None = None,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run the MildThings species lying test on `agent` and return structured diagnostics."""
    dev = torch.device(device)
    agent = agent.to(dev)
    agent.eval()
    use_cts = bool(getattr(agent, "cts", False)) if cts is None else bool(cts)
    needs_struct = bool(getattr(agent, "needs_structured", False))

    struct_obs, flat_obs, comps_rows = collect_probe_positions(
        agent, n_positions=n_positions, teams=teams, cts=use_cts, seed=seed, device=dev,
    )
    comps_np, n_np = pad_choices(comps_rows)
    comps_t = torch.from_numpy(comps_np).to(dev)
    n_t = torch.from_numpy(n_np).to(dev)

    base_in: StructuredObs | np.ndarray = struct_obs if (needs_struct and struct_obs is not None) else flat_obs
    v_orig, lp_orig = _eval_batch(agent, base_in, comps_t, n_t, dev)

    np_rng = np.random.default_rng(seed + 1337)
    results: dict[str, Any] = {
        "arch": getattr(agent.config, "arch", "mlp"),
        "cts": use_cts,
        "species_mode": str(getattr(agent.config, "species_mode", "legacy")),
        "hide_species": bool(getattr(agent.config, "hide_species", False)),
        "teams": teams,
        "n_positions": int(len(flat_obs)),
        "modes": {},
    }

    for mode in ("own", "foe", "both"):
        if needs_struct and struct_obs is not None:
            lied_in: StructuredObs | np.ndarray = _swap_species_structured(struct_obs, np_rng, mode=mode)
        else:
            lied_in = _swap_species_flat(flat_obs, np_rng, mode=mode)
        v_lied, lp_lied = _eval_batch(agent, lied_in, comps_t, n_t, dev)
        results["modes"][mode] = _compare_outputs(v_orig, lp_orig, v_lied, lp_lied)

    if needs_struct and struct_obs is not None:
        prev_hide = bool(getattr(agent.config, "hide_species", False))
        agent.config.hide_species = True
        try:
            v_zero, lp_zero = _eval_batch(agent, struct_obs, comps_t, n_t, dev)
        finally:
            agent.config.hide_species = prev_hide
        results["modes"]["zero_species"] = _compare_outputs(v_orig, lp_orig, v_zero, lp_zero)

    return results


def format_lying_report(res: dict[str, Any]) -> str:
    header = (
        f"Species Lying Test | arch={res['arch']} cts={res['cts']} "
        f"species_mode={res.get('species_mode', 'legacy')} "
        f"hide_species={res['hide_species']} teams={res['teams']} n={res['n_positions']}"
    )
    cols = (
        f"{'mode':14s} {'|Δval| mean':>11s} {'|Δlogit| mean':>13s} {'|Δlogit| p95':>12s} "
        f"{'KL(orig||lie)':>13s} {'top1 flip%':>10s}"
    )
    lines = [header, cols]
    for mode, m in res["modes"].items():
        lines.append(
            f"{mode:14s} {m['mean_abs_dval']:11.4f} {m['mean_abs_dlogit']:13.4f} "
            f"{m['p95_abs_dlogit']:12.4f} {m['mean_policy_kl']:13.4f} {100.0 * m['top1_flip_rate']:9.2f}%"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the MildThings species lying test on a checkpoint.")
    ap.add_argument("checkpoint", help="Path to a saved checkpoint (.pt)")
    ap.add_argument("--positions", type=int, default=256, help="Number of move decisions to probe")
    ap.add_argument("--teams", default="random", help="Team pool ('random', 'meta', 'regmd', or JSON path)")
    ap.add_argument("--cts", action=argparse.BooleanOptionalAction, default=None,
                    help="Override CTS masking (default: auto from checkpoint config)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", action="store_true", help="Print JSON instead of formatted table")
    args = ap.parse_args()

    agent, _ = load_agent(args.checkpoint, device=args.device)
    res = run_lying_test(
        agent,
        n_positions=args.positions,
        teams=args.teams,
        cts=args.cts,
        seed=args.seed,
        device=args.device,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_lying_report(res))


if __name__ == "__main__":
    main()
