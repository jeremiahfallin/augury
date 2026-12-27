"""Per-species winrate & model-valuation evaluator (`ppk-species`).

Measures both:
1. **Actual species performance** across simulated battles (non-mirror team WR, brought WR,
   benched WR, lead WR, vs-species WR, and Ridge-adjusted win-rate impact controlling for
   teammates and opponents).
2. **How good the model thinks each Pokémon is** — completely independent of whether the
   checkpoint uses species ID embeddings (`id`), legal movepool bags (`movepool`), or pure
   stats/types/moves (`none`):
   - **Model Pred WR**: mean Team Preview value-head win probability `(V_tp + 1) / 2` when the
     species is on our team (non-mirror).
   - **Model Impact (pp)**: Ridge-adjusted Team Preview value impact (`p_tp ≈ Σ_own w - Σ_foe w`)
     in percentage points, isolating how much win probability the model attributes specifically to
     that Pokémon while controlling for teammates and opponents.
   - **Bring % & Lead %**: how often the model chooses to bring (4/6 = 66.7% baseline) and lead
     (2/6 = 33.3% baseline) the species at Team Preview.
   - **Calibration Gap**: `Model Pred WR - Actual WR` (and `Model Impact - Actual Impact`) to
     highlight which Pokémon the model overrates vs underrates.

Outputs `runs/<report>/species.json`, automatically discovered by the Training Dashboard's
**Species Meta** tab (`ppk-dash`).

Examples:
    uv run ppk-species runs/xformer-md-cts-007/latest.pt --teams meta --battles 2000
    uv run ppk-species runs/xformer-md-cts-007/latest.pt --opponent heuristic --battles 1000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .actions import NULL, PICKS, PREVIEW, REQUEST_STATE, TEAM_PREVIEW
from .agent import load_agent
from .arena import Arena, Player, PolicyPlayer, normalize_builtin_opponent
from .bring_value import load_bring_model
from .engine import PROJECT_DIR, active_format_id, active_regulation_dir, engine_commit, regulation_vocab
from .features import TEAM_SIZE, check_engine
from .structured import check_structured_engine
from .teams import build_team_pool


@dataclass(slots=True)
class BattleSpeciesSample:
    """One side's Team Preview snapshot + final outcome from a completed battle."""

    own_species: tuple[int, ...]
    foe_species: tuple[int, ...]
    brought_species: tuple[int, ...]
    lead_species: tuple[int, ...]
    v_tp: float
    v_t1: float | None
    outcome: float  # 1.0 = win, 0.0 = loss, 0.5 = draw


def load_species_catalog() -> dict[int, dict[str, Any]]:
    """Map 1-indexed engine species IDs to `{id, name, types, bst}` metadata."""
    reg_dir = active_regulation_dir()
    if reg_dir is None:
        return {}
    try:
        vocab = regulation_vocab(reg_dir)["species"]
        raw_rows = json.loads((reg_dir / "species.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return {}

    by_id: dict[str, dict[str, Any]] = {}
    for row in raw_rows:
        sp_id = str(row.get("id") or "").strip().lower()
        if not sp_id:
            continue
        bs = row.get("baseStats") or {}
        bst = int(row.get("bst") or sum(int(v) for v in bs.values()))
        by_id[sp_id] = {
            "id": sp_id,
            "name": str(row.get("name") or sp_id),
            "types": [str(t) for t in (row.get("types") or ())],
            "bst": bst,
        }

    catalog: dict[int, dict[str, Any]] = {}
    for idx in range(1, len(vocab)):
        sp_id = vocab[idx]
        meta = by_id.get(sp_id)
        if meta is not None:
            catalog[idx] = dict(meta)
        else:
            catalog[idx] = {
                "id": sp_id,
                "name": sp_id.title(),
                "types": [],
                "bst": 0,
            }
    return catalog


def _ridge_species_impact(
    samples: list[BattleSpeciesSample],
    species_ids: list[int],
    targets: np.ndarray,
    *,
    ridge_alpha: float = 20.0,
) -> dict[int, float]:
    """Fit Ridge regression `target - mean ≈ Σ_{s in own} w_s - Σ_{s in foe} w_s`.

    Returns per-species impact in percentage points (`w_s * 100`).
    Mirror appearances on both sides cancel to 0 automatically in the design matrix.
    """
    m = len(species_ids)
    n = len(samples)
    if m == 0 or n == 0:
        return {}

    idx_of = {sp: i for i, sp in enumerate(species_ids)}
    X = np.zeros((n, m), dtype=np.float64)
    for row_i, rec in enumerate(samples):
        for sp in set(rec.own_species):
            col = idx_of.get(sp)
            if col is not None:
                X[row_i, col] += 1.0
        for sp in set(rec.foe_species):
            col = idx_of.get(sp)
            if col is not None:
                X[row_i, col] -= 1.0

    y = np.asarray(targets, dtype=np.float64) - float(np.mean(targets))
    xtx = X.T @ X
    xtx[np.diag_indices(m)] += float(max(ridge_alpha, 1e-6))
    xty = X.T @ y
    try:
        w = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    return {sp: float(w[i] * 100.0) for i, sp in enumerate(species_ids)}


def _pearson_r(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-9 or sb < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def aggregate_species_stats(
    samples: list[BattleSpeciesSample],
    catalog: dict[int, dict[str, Any]] | None = None,
    *,
    ridge_alpha: float = 20.0,
) -> dict[str, Any]:
    """Compute per-species actual winrates and model valuation statistics from battle samples."""
    cat = catalog or {}
    n_samples = len(samples)
    if n_samples == 0:
        return {
            "summary": {
                "samples": 0,
                "species_count": 0,
                "overall_wr": None,
                "overall_pred_wr": None,
                "corr_pred_actual": None,
                "corr_impact": None,
            },
            "species": [],
        }

    # Accumulators per species_id
    acc: dict[int, dict[str, float]] = {}

    def _slot(sp: int) -> dict[str, float]:
        d = acc.get(sp)
        if d is None:
            d = {
                "games": 0.0,
                "nm_games": 0.0,
                "nm_wins": 0.0,
                "nm_losses": 0.0,
                "nm_ties": 0.0,
                "nm_score": 0.0,
                "nm_pred_sum": 0.0,
                "brought_games": 0.0,
                "brought_nm_games": 0.0,
                "brought_nm_score": 0.0,
                "brought_t1_n": 0.0,
                "brought_t1_pred_sum": 0.0,
                "benched_nm_games": 0.0,
                "benched_nm_score": 0.0,
                "lead_games": 0.0,
                "lead_nm_games": 0.0,
                "lead_nm_score": 0.0,
                "vs_games": 0.0,
                "vs_score": 0.0,
                "vs_pred_sum": 0.0,
            }
            acc[sp] = d
        return d

    p_tp_arr = np.empty(n_samples, dtype=np.float64)
    out_arr = np.empty(n_samples, dtype=np.float64)

    for i, rec in enumerate(samples):
        p_tp = float(np.clip(0.5 * (rec.v_tp + 1.0), 0.0, 1.0))
        p_t1 = float(np.clip(0.5 * (rec.v_t1 + 1.0), 0.0, 1.0)) if rec.v_t1 is not None else None
        p_tp_arr[i] = p_tp
        out_arr[i] = rec.outcome

        own_set = {sp for sp in rec.own_species if sp > 0}
        foe_set = {sp for sp in rec.foe_species if sp > 0}
        brought_set = {sp for sp in rec.brought_species if sp > 0}
        lead_set = {sp for sp in rec.lead_species if sp > 0}

        for sp in own_set:
            d = _slot(sp)
            d["games"] += 1.0
            is_mirror = sp in foe_set
            is_brought = sp in brought_set
            is_lead = sp in lead_set
            if is_brought:
                d["brought_games"] += 1.0
            if is_lead:
                d["lead_games"] += 1.0
            if not is_mirror:
                d["nm_games"] += 1.0
                d["nm_score"] += rec.outcome
                if rec.outcome > 0.75:
                    d["nm_wins"] += 1.0
                elif rec.outcome < 0.25:
                    d["nm_losses"] += 1.0
                else:
                    d["nm_ties"] += 1.0
                d["nm_pred_sum"] += p_tp
                if is_brought:
                    d["brought_nm_games"] += 1.0
                    d["brought_nm_score"] += rec.outcome
                    if p_t1 is not None:
                        d["brought_t1_n"] += 1.0
                        d["brought_t1_pred_sum"] += p_t1
                else:
                    d["benched_nm_games"] += 1.0
                    d["benched_nm_score"] += rec.outcome
                if is_lead:
                    d["lead_nm_games"] += 1.0
                    d["lead_nm_score"] += rec.outcome

        for sp in foe_set:
            if sp in own_set:
                continue
            d = _slot(sp)
            d["vs_games"] += 1.0
            d["vs_score"] += rec.outcome
            d["vs_pred_sum"] += p_tp

    species_ids = sorted(acc.keys())
    model_imp = _ridge_species_impact(samples, species_ids, p_tp_arr, ridge_alpha=ridge_alpha)
    actual_imp = _ridge_species_impact(samples, species_ids, out_arr, ridge_alpha=ridge_alpha)

    rows: list[dict[str, Any]] = []
    corr_pred_x: list[float] = []
    corr_pred_y: list[float] = []
    corr_imp_x: list[float] = []
    corr_imp_y: list[float] = []

    for sp in species_ids:
        d = acc[sp]
        meta = cat.get(sp) or {"id": f"species_{sp}", "name": f"Species #{sp}", "types": [], "bst": 0}
        games = int(d["games"])
        nm_games = int(d["nm_games"])
        win_rate = (d["nm_score"] / nm_games) if nm_games > 0 else None
        ci95 = (
            1.96 * math.sqrt(max(win_rate * (1.0 - win_rate), 0.0) / nm_games)
            if (win_rate is not None and nm_games > 0)
            else None
        )
        model_pred_wr = (d["nm_pred_sum"] / nm_games) if nm_games > 0 else None
        bring_rate = (d["brought_games"] / games) if games > 0 else None
        lead_rate = (d["lead_games"] / games) if games > 0 else None
        brought_wr = (d["brought_nm_score"] / d["brought_nm_games"]) if d["brought_nm_games"] > 0 else None
        benched_wr = (d["benched_nm_score"] / d["benched_nm_games"]) if d["benched_nm_games"] > 0 else None
        lead_wr = (d["lead_nm_score"] / d["lead_nm_games"]) if d["lead_nm_games"] > 0 else None
        t1_pred_wr = (d["brought_t1_pred_sum"] / d["brought_t1_n"]) if d["brought_t1_n"] > 0 else None
        vs_games = int(d["vs_games"])
        vs_win_rate = (d["vs_score"] / vs_games) if vs_games > 0 else None
        model_vs_pred_wr = (d["vs_pred_sum"] / vs_games) if vs_games > 0 else None

        m_imp = model_imp.get(sp, 0.0)
        a_imp = actual_imp.get(sp, 0.0)
        val_gap_pp = (
            (model_pred_wr - win_rate) * 100.0
            if (model_pred_wr is not None and win_rate is not None)
            else None
        )
        impact_gap_pp = m_imp - a_imp

        if nm_games >= 15 and model_pred_wr is not None and win_rate is not None:
            corr_pred_x.append(model_pred_wr)
            corr_pred_y.append(win_rate)
            corr_imp_x.append(m_imp)
            corr_imp_y.append(a_imp)

        rows.append({
            "species_id": sp,
            "id": meta["id"],
            "name": meta["name"],
            "types": list(meta["types"]),
            "bst": int(meta["bst"]),
            "games": games,
            "usage_pct": (games / n_samples) * 100.0,
            "non_mirror_games": nm_games,
            "wins": int(d["nm_wins"]),
            "losses": int(d["nm_losses"]),
            "ties": int(d["nm_ties"]),
            "win_rate": round(win_rate, 5) if win_rate is not None else None,
            "ci95": round(ci95, 5) if ci95 is not None else None,
            "model_pred_wr": round(model_pred_wr, 5) if model_pred_wr is not None else None,
            "t1_pred_wr": round(t1_pred_wr, 5) if t1_pred_wr is not None else None,
            "model_impact_pp": round(m_imp, 3),
            "actual_impact_pp": round(a_imp, 3),
            "val_gap_pp": round(val_gap_pp, 3) if val_gap_pp is not None else None,
            "impact_gap_pp": round(impact_gap_pp, 3),
            "bring_rate": round(bring_rate, 5) if bring_rate is not None else None,
            "lead_rate": round(lead_rate, 5) if lead_rate is not None else None,
            "brought_games": int(d["brought_nm_games"]),
            "brought_wr": round(brought_wr, 5) if brought_wr is not None else None,
            "benched_wr": round(benched_wr, 5) if benched_wr is not None else None,
            "lead_games": int(d["lead_nm_games"]),
            "lead_wr": round(lead_wr, 5) if lead_wr is not None else None,
            "vs_games": vs_games,
            "vs_win_rate": round(vs_win_rate, 5) if vs_win_rate is not None else None,
            "model_vs_pred_wr": round(model_vs_pred_wr, 5) if model_vs_pred_wr is not None else None,
        })

    rows.sort(key=lambda r: (r["model_impact_pp"], r["games"]), reverse=True)
    return {
        "summary": {
            "samples": n_samples,
            "species_count": len(rows),
            "overall_wr": round(float(np.mean(out_arr)), 5),
            "overall_pred_wr": round(float(np.mean(p_tp_arr)), 5),
            "corr_pred_actual": round(r, 4) if (r := _pearson_r(corr_pred_x, corr_pred_y)) is not None else None,
            "corr_impact": round(r2, 4) if (r2 := _pearson_r(corr_imp_x, corr_imp_y)) is not None else None,
        },
        "species": rows,
    }


def _decode_preview_picks(comp_row: np.ndarray, extra_row: np.ndarray, mon_ids_row: np.ndarray) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Decode brought (4) and lead (2) species IDs from a chosen Team Preview component row."""
    brought: list[int] = []
    leads: list[int] = []
    for c_raw in comp_row:
        c = int(c_raw)
        if c == NULL or c < PREVIEW:
            continue
        rem = c - PREVIEW
        pick_slot = rem // PICKS  # 0..5 live slot
        pos_q = rem % PICKS       # 0,1 = lead; 2,3 = back
        if not (0 <= pick_slot < TEAM_SIZE):
            continue
        team_idx = int(round(float(extra_row[pick_slot])))
        if not (0 <= team_idx < TEAM_SIZE):
            team_idx = pick_slot
        sp = int(mon_ids_row[team_idx, 0])
        if sp > 0:
            brought.append(sp)
            if pos_q < 2:
                leads.append(sp)
    return tuple(brought), tuple(leads)


def evaluate_species(
    checkpoint: str | Path,
    *,
    opponent: str = "self",
    teams: str = "meta",
    battles: int = 2000,
    envs: int = 128,
    max_decisions: int = 400,
    seed: int = 1337,
    cts: bool | None = None,
    greedy: bool = False,
    bring_model_path: str | Path | None = None,
    bring_mode: str = "marginal",
    loops: int | None = None,
    ridge_alpha: float = 20.0,
    device: str | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Run batched battles and return a complete dashboard-ready `species.json` report."""
    check_engine()
    check_structured_engine()
    t0 = time.perf_counter()

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(checkpoint)
    agent, ckpt = load_agent(ckpt_path, dev)
    agent.eval()

    ckpt_cfg = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else {}
    if cts is None:
        cts = bool(getattr(agent, "cts", False) or ckpt_cfg.get("cts", False) or ckpt.get("cts", False))

    bring_model = None
    if bring_model_path:
        bring_model, _ = load_bring_model(Path(bring_model_path), dev)
        bring_model.eval()

    player_a = PolicyPlayer(
        agent,
        dev,
        greedy=greedy,
        loops=loops,
        bring_model=bring_model,
        bring_mode=bring_mode,
        amp=(dev.startswith("cuda")),
    )

    opp_spec = opponent.strip()
    builtin_opp: str | None = None
    player_b: Player | None = None
    is_selfplay = opp_spec.lower() in ("self", "mirror", "")
    if is_selfplay:
        player_b = player_a
        opp_label = "self"
    else:
        maybe_builtin = normalize_builtin_opponent(opp_spec)
        if maybe_builtin is not None:
            builtin_opp = maybe_builtin
            opp_label = maybe_builtin
        else:
            opp_agent, _ = load_agent(Path(opp_spec), dev)
            opp_agent.eval()
            player_b = PolicyPlayer(
                opp_agent,
                dev,
                greedy=greedy,
                loops=loops,
                amp=(dev.startswith("cuda")),
            )
            opp_label = Path(opp_spec).name

    rng = random.Random(seed)
    torch.manual_seed(seed)
    pool, _ = build_team_pool(teams, rng)
    n_envs = min(envs, max(1, battles))

    if builtin_opp is not None:
        arena = Arena(
            n_envs,
            None,
            rng,
            max_decisions=max_decisions,
            total=battles,
            team_pool=pool,
            builtin_opponent=builtin_opp,
            learner=player_a,
            threads=threads,
            paired_matchups=True,
            cts=cts,
        )
    else:
        assert player_b is not None
        if is_selfplay:
            def pairing(_idx):
                return (player_a, player_a)
        else:
            def pairing(idx):
                return (player_a, player_b) if (idx % 2 == 0) else (player_b, player_a)
        arena = Arena(
            n_envs,
            pairing,
            rng,
            max_decisions=max_decisions,
            total=battles,
            team_pool=pool,
            threads=threads,
            paired_matchups=not is_selfplay,
            cts=cts,
        )

    # Active per-(battle_slot, side) Team Preview & Turn 1 snapshots until battle finishes
    pending: dict[tuple[int, int], dict[str, Any]] = {}
    samples: list[BattleSpeciesSample] = []
    completed_battles = 0
    panics = 0

    while arena.running:
        # For non-structured (flat MLP) agents, snapshot structured obs only on Team Preview rounds.
        tp_mon_ids: np.ndarray | None = None
        tp_extra: np.ndarray | None = None
        if not player_a.needs_structured and (arena.obs[:, REQUEST_STATE] == TEAM_PREVIEW).any():
            s_all = arena._ensure_structured()
            tp_mon_ids = s_all.mon_ids.copy()
            tp_extra = s_all.extra.copy()

        acted, finished = arena.round()
        rd = acted.get(player_a)
        if rd is not None and len(rd.slots) > 0:
            vals = rd.extra.get("value")
            if vals is not None:
                for pos, slot_raw in enumerate(rd.slots):
                    slot = int(slot_raw)
                    b_idx, side = slot >> 1, slot & 1
                    key = (b_idx, side)
                    req_state = int(rd.obs[pos, REQUEST_STATE])
                    v = float(vals[pos])
                    if req_state == TEAM_PREVIEW:
                        if rd.struct is not None:
                            m_row = rd.struct.mon_ids[pos]
                            e_row = rd.struct.extra[pos]
                        else:
                            assert tp_mon_ids is not None and tp_extra is not None
                            m_row = tp_mon_ids[slot]
                            e_row = tp_extra[slot]
                        own_sp = tuple(int(m_row[j, 0]) for j in range(TEAM_SIZE) if int(m_row[j, 0]) > 0)
                        foe_sp = tuple(int(m_row[TEAM_SIZE + j, 0]) for j in range(TEAM_SIZE) if int(m_row[TEAM_SIZE + j, 0]) > 0)
                        chosen_idx = int(rd.actions[pos])
                        comp_row = rd.comps[pos][chosen_idx] if chosen_idx < len(rd.comps[pos]) else np.full(4, NULL)
                        brought_sp, lead_sp = _decode_preview_picks(comp_row, e_row, m_row)
                        pending[key] = {
                            "own_species": own_sp,
                            "foe_species": foe_sp,
                            "brought_species": brought_sp,
                            "lead_species": lead_sp,
                            "v_tp": v,
                            "v_t1": None,
                        }
                    elif key in pending and pending[key]["v_t1"] is None:
                        pending[key]["v_t1"] = v

        for fin in finished:
            b_idx = fin.battle
            if fin.reason == "panic":
                panics += 1
                pending.pop((b_idx, 0), None)
                pending.pop((b_idx, 1), None)
                continue
            completed_battles += 1
            for side in (0, 1):
                rec = pending.pop((b_idx, side), None)
                if rec is None:
                    continue
                if fin.winner is None:
                    outcome = 0.5
                else:
                    outcome = 1.0 if fin.winner == side else 0.0
                samples.append(
                    BattleSpeciesSample(
                        own_species=rec["own_species"],
                        foe_species=rec["foe_species"],
                        brought_species=rec["brought_species"],
                        lead_species=rec["lead_species"],
                        v_tp=rec["v_tp"],
                        v_t1=rec["v_t1"],
                        outcome=outcome,
                    )
                )

    catalog = load_species_catalog()
    agg = aggregate_species_stats(samples, catalog, ridge_alpha=ridge_alpha)
    elapsed_s = round(time.perf_counter() - t0, 2)

    acfg = getattr(agent, "config", None)
    arch = str(getattr(acfg, "arch", None) or ckpt.get("arch") or type(agent).__name__)
    species_mode = getattr(acfg, "species_mode", None)
    if species_mode is None and hasattr(acfg, "hide_species"):
        species_mode = "none" if acfg.hide_species else "legacy"

    return {
        "version": 1,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine_commit": engine_commit(),
        "format": active_format_id(),
        "checkpoint": str(ckpt_path),
        "arch": arch,
        "species_mode": species_mode or "legacy",
        "opponent": opp_label,
        "teams": teams,
        "cts": bool(cts),
        "greedy": bool(greedy),
        "bring_model": str(bring_model_path) if bring_model_path else None,
        "battles": completed_battles,
        "panics": panics,
        "ridge_alpha": ridge_alpha,
        "seconds": elapsed_s,
        "summary": agg["summary"],
        "species": agg["species"],
    }


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", s).strip("-") or "report"


def _fmt_pct(v: float | None) -> str:
    return "   —  " if v is None else f"{v * 100:5.1f}%"


def _fmt_pp(v: float | None) -> str:
    return "   —  " if v is None else f"{v:+5.1f}pp"


def print_species_summary(report: dict[str, Any], *, min_games: int = 10, top_n: int = 15) -> None:
    s = report["summary"]
    print(
        f"\nSpecies report: {report['checkpoint']} vs {report['opponent']} "
        f"({report['teams']}, {'CTS' if report['cts'] else 'OTS'}, species_mode={report['species_mode']})"
    )
    print(
        f"  battles={report['battles']}  samples={s['samples']}  species={s['species_count']}  "
        f"overall_wr={_fmt_pct(s['overall_wr']).strip()}  model_pred={_fmt_pct(s['overall_pred_wr']).strip()}  "
        f"r(pred,actual)={s['corr_pred_actual']}  r(impact)={s['corr_impact']}  time={report['seconds']}s"
    )
    rows = [r for r in report["species"] if r["non_mirror_games"] >= min_games]
    if not rows:
        rows = list(report["species"])
    print(f"\nTop {min(top_n, len(rows))} by Model Impact (min_games={min_games}):")
    hdr = f"  {'Pokemon':22s} {'G(nm)':>6s} {'Actual':>7s} {'Model':>7s} {'M.Imp':>8s} {'Gap':>8s} {'Bring':>7s} {'Lead':>7s} {'vsWR':>7s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows[:top_n]:
        print(
            f"  {r['name'][:22]:22s} {r['non_mirror_games']:6d} "
            f"{_fmt_pct(r['win_rate']):>7s} {_fmt_pct(r['model_pred_wr']):>7s} "
            f"{_fmt_pp(r['model_impact_pp']):>8s} {_fmt_pp(r['val_gap_pp']):>8s} "
            f"{_fmt_pct(r['bring_rate']):>7s} {_fmt_pct(r['lead_rate']):>7s} "
            f"{_fmt_pct(r['vs_win_rate']):>7s}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate per-species winrates and model valuations for the dashboard.")
    ap.add_argument("checkpoint", type=Path, help="checkpoint .pt file to evaluate")
    ap.add_argument("--opponent", default="self", help="'self' (default), builtin ('heuristic', 'maxbp', 'random'), or .pt path")
    ap.add_argument("--teams", default="meta", help="team pool spec (default: meta)")
    ap.add_argument("--battles", type=int, default=2000, help="number of battles to simulate (default: 2000)")
    ap.add_argument("--envs", type=int, default=128, help="parallel VecEnv slots (default: 128)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--cts", action=argparse.BooleanOptionalAction, default=None, help="override CTS masking (default: from checkpoint)")
    ap.add_argument("--greedy", action="store_true", help="greedy argmax actions instead of sampling")
    ap.add_argument("--bring-model", type=Path, default=None, help="optional dedicated Team Preview bring-value checkpoint")
    ap.add_argument("--bring-mode", default="marginal", choices=("marginal", "nash"))
    ap.add_argument("--loops", type=int, default=None, help="override transformer recurrence loops")
    ap.add_argument("--ridge-alpha", type=float, default=20.0, help="Ridge regularization for controlled species impact")
    ap.add_argument("--min-games", type=int, default=15, help="minimum non-mirror games for CLI printout")
    ap.add_argument("--out", type=Path, default=None, help="output directory (writes <out>/species.json; default: runs/species-<name>)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    report = evaluate_species(
        args.checkpoint,
        opponent=args.opponent,
        teams=args.teams,
        battles=args.battles,
        envs=args.envs,
        seed=args.seed,
        cts=args.cts,
        greedy=args.greedy,
        bring_model_path=args.bring_model,
        bring_mode=args.bring_mode,
        loops=args.loops,
        ridge_alpha=args.ridge_alpha,
        device=args.device,
        threads=args.threads,
    )

    if args.out is not None:
        out_dir = args.out
    else:
        run_stem = args.checkpoint.parent.name if args.checkpoint.parent.name not in ("", ".", "runs") else args.checkpoint.stem
        opp_tag = _slug(report["opponent"])
        teams_tag = _slug(Path(args.teams).stem if args.teams.endswith(".json") else args.teams)
        out_dir = PROJECT_DIR / "runs" / f"species-{_slug(run_stem)}-{opp_tag}-{teams_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "species.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_species_summary(report, min_games=args.min_games)
    print(f"\nSaved dashboard species report -> {out_file}")


if __name__ == "__main__":
    main()
