"""Forensic analyzer for saved deterministic Showdown `replays/*.json` (`ppk-showdown --save-replays`).

Replays every battle identically in `ppk_py.Env` and diagnoses:
1. **Team Preview / Turn 1 edge & Lead-Throw Verification:** mean Turn 1 `V_hat` and unbiased
   `MC-R` win expectation, plus peak-turn and biggest-drop `MC-R` checks on losses to separate
   *phantom leads* (value-net overconfidence) from *confirmed real throws*.
2. **Phase- and confidence-bucketed value calibration:** predicted WR vs actual WR, bias, BCE,
   and Brier score across Early (T1-T3), Mid (T4-T6), and Late (T7+) turns.
3. **Opponent move predictability & `K_opp` coverage:** where our `policy` and `blend` rank
   the opponent's actual committed choices (Top-1/5/10/14/20 recall, broken down by Protect,
   Switch, Double-Switch, and Attack turns).
4. **Where losses happen:** Turn 1 lead deficit vs Early (T1-T3) vs Mid (T4-T6) vs Endgame (T7+),
   plus biggest negative `ΔV` swings and whether search overrode raw `#1`.
5. **Readable turn-by-turn walkthroughs** of representative losses (teams, leads, active HP%,
   field conditions, both sides' choices, policy ranks, value trajectory, and `MC-R` checks).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import ppk_py
import torch

from .actions import encode_env_actions
from .agent import choice_logits, load_agent
from .cts import SingleEnvCTSTracker
from .features import check_engine
from .move_style import MoveStyleCounter, format_style_table
from .structured import StructuredObs, check_structured_engine, inject_world_stats, observe_env_structured
from .value_ft import MCRolloutLabeler


def _phase_bucket(turn_no: int) -> str:
    if turn_no <= 3:
        return "early"
    if turn_no <= 6:
        return "mid"
    return "late"


_CONF_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("V <= -0.50", -float("inf"), -0.50),
    ("[-0.50, -0.25)", -0.50, -0.25),
    ("[-0.25, +0.25)", -0.25, 0.25),
    ("[+0.25, +0.50)", 0.25, 0.50),
    ("V >= +0.50", 0.50, float("inf")),
)


def compute_calibration_stats(
    vals: list[float] | np.ndarray,
    outcomes: list[float] | np.ndarray,
    *,
    lead_thresh: float = 0.25,
) -> dict[str, Any]:
    """Compute value calibration metrics for `vals` in `[-1, 1]` against binary `outcomes` in `{0, 1}`."""
    v = np.asarray(vals, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    n = int(len(v))
    if n == 0:
        return {
            "n": 0,
            "mean_v": None,
            "pred_wr": None,
            "actual_wr": None,
            "bias": None,
            "bce": None,
            "brier": None,
            "lead_n": 0,
            "lead_pred_wr": None,
            "lead_actual_wr": None,
            "lead_bias": None,
        }
    p_raw = np.clip(0.5 * (v + 1.0), 0.0, 1.0)
    p = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
    pred_wr = float(np.mean(p_raw))
    actual_wr = float(np.mean(y))
    bce = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p_raw - y) ** 2))

    lead_mask = v >= lead_thresh
    lead_n = int(np.sum(lead_mask))
    if lead_n > 0:
        lead_pred = float(np.mean(p_raw[lead_mask]))
        lead_actual = float(np.mean(y[lead_mask]))
        lead_bias = lead_pred - lead_actual
    else:
        lead_pred = lead_actual = lead_bias = None

    return {
        "n": n,
        "mean_v": float(np.mean(v)),
        "pred_wr": pred_wr,
        "actual_wr": actual_wr,
        "bias": pred_wr - actual_wr,
        "bce": bce,
        "brier": brier,
        "lead_n": lead_n,
        "lead_pred_wr": lead_pred,
        "lead_actual_wr": lead_actual,
        "lead_bias": lead_bias,
    }


def compute_confidence_buckets(
    vals: list[float] | np.ndarray,
    outcomes: list[float] | np.ndarray,
) -> list[dict[str, Any]]:
    """Bucket `(v, outcome)` pairs into symmetric value-confidence bins."""
    v = np.asarray(vals, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for i, (label, lo, hi) in enumerate(_CONF_BUCKETS):
        if i == 0:
            mask = v <= hi
        elif i == len(_CONF_BUCKETS) - 1:
            mask = v >= lo
        else:
            mask = (v >= lo) & (v < hi)
        st = compute_calibration_stats(v[mask], y[mask])
        rows.append({"label": label, **st})
    return rows


def classify_lead_loss(peak_mc: float, *, lead_thresh: float = 0.25, phantom_thresh: float = 0.05) -> str:
    """Classify a loss where `peak_v >= lead_thresh` using unbiased `peak_mc`."""
    if peak_mc >= lead_thresh:
        return "confirmed_throw"
    if peak_mc < phantom_thresh:
        return "phantom_lead"
    return "mild_lead"


def _categorize_choice(choice: str) -> str:
    parts = [p.strip() for p in choice.split(",")]
    n_sw = sum(p.startswith("switch ") for p in parts)
    has_prot = any(
        any(w in p for w in ("protect", "detect", "kingsshield", "spikyshield", "banefulbunker", "wideguard", "quickguard", "endure"))
        for p in parts
    )
    has_setup = any(
        any(w in p for w in ("tailwind", "trickroom", "nastyplot", "swordsdance", "calmmind", "dragondance", "quiverdance", "bellydrum", "coaching", "helpinghand", "followme", "ragepowder", "allyswitch", "fakeout"))
        for p in parts
    )
    if n_sw >= 2:
        return "double_switch"
    if n_sw == 1:
        return "switch+action"
    if has_prot:
        return "has_protect"
    if has_setup:
        return "has_support_setup"
    return "attack_attack"


def _fmt_active(side_obs: dict[str, Any]) -> str:
    parts = []
    for m in side_obs["pokemon"]:
        if m.get("active"):
            sp = m.get("species", "?")
            cond = m.get("condition", "?")
            bst = m.get("boosts") or {}
            b_str = ",".join(f"{k}{v:+d}" for k, v in bst.items() if v)
            b_part = f"({b_str})" if b_str else ""
            parts.append(f"{sp} {cond}{b_part}")
    alive = sum(1 for m in side_obs["pokemon"] if not m.get("fainted", False))
    return f"[{alive}/4] " + " + ".join(parts)


def _fmt_field(obs: dict[str, Any]) -> str:
    f = obs.get("field") or {}
    tags = []
    if f.get("weather"):
        tags.append(f"W:{f['weather']}")
    if f.get("terrain"):
        tags.append(f"T:{f['terrain']}")
    pw = f.get("pseudoWeather") or {}
    if isinstance(pw, dict):
        for k in pw:
            tags.append(str(k))
    elif isinstance(pw, list):
        for k in pw:
            tags.append(str(k))
    for label, key in (("self", "self"), ("foe", "foe")):
        sc = (obs.get(key) or {}).get("sideConditions") or {}
        if isinstance(sc, dict):
            for k in sc:
                tags.append(f"{label}:{k}")
        elif isinstance(sc, list):
            for k in sc:
                tags.append(f"{label}:{k}")
    return ", ".join(tags) if tags else "clear"


@torch.no_grad()
def _eval_side(
    agent: torch.nn.Module,
    val_agent: torch.nn.Module | None,
    env: ppk_py.Env,
    side: int,
    device: torch.device,
    *,
    loops: int | None = None,
    need_aux: bool = False,
    struct_obs: StructuredObs | None = None,
    opp_struct_raw: StructuredObs | None = None,
) -> tuple[np.ndarray, float, float, torch.Tensor | None]:
    obs_flat = np.frombuffer(env.observation_array(side), dtype=np.float32).copy()
    comps = encode_env_actions(env, side, obs_flat)
    needs_struct = bool(getattr(agent, "needs_structured", False))
    s_obs_local = struct_obs
    if needs_struct:
        if s_obs_local is None:
            s_obs_local = observe_env_structured(env, side, obs_flat)
        obs_t: torch.Tensor | StructuredObs = StructuredObs.stack([s_obs_local]).to(device)
    else:
        obs_t = torch.from_numpy(obs_flat[None]).to(device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        if need_aux and getattr(agent, "aux", None) and "opp" in agent.aux:
            if needs_struct:
                logits, val, pair, aux_out = agent(obs_t, aux=True, loops=loops)
            else:
                logits, val, pair, aux_out = agent(obs_t, aux=True)
            opp_aux = aux_out["opp"].float()
        else:
            if needs_struct:
                logits, val, pair = agent(obs_t, aux=False, loops=loops)
            else:
                logits, val, pair = agent(obs_t, aux=False)
            opp_aux = None
        if val_agent is not None:
            v_needs_struct = bool(getattr(val_agent, "needs_structured", False))
            if v_needs_struct:
                if s_obs_local is None:
                    s_obs_local = observe_env_structured(env, side, obs_flat)
                v_s_in = s_obs_local
                if bool(getattr(val_agent, "world_stats", False)):
                    opp_s = opp_struct_raw
                    if opp_s is None:
                        opp_flat = np.frombuffer(env.observation_array(1 - side), dtype=np.float32).copy()
                        opp_s = observe_env_structured(env, 1 - side, opp_flat)
                    v_s_in = inject_world_stats(v_s_in, opp_s)
                v_obs: torch.Tensor | StructuredObs = StructuredObs.stack([v_s_in]).to(device)
            else:
                v_obs = torch.from_numpy(obs_flat[None]).to(device)
            v_cal = val_agent(v_obs, aux=False, loops=loops)[1] if v_needs_struct else val_agent(v_obs, aux=False)[1]
        else:
            v_cal = val
    logits, val, pair = logits.float(), val.float(), pair.float()
    comps_t = torch.from_numpy(comps[None]).to(device)
    n_t = torch.tensor([len(comps)], device=device)
    scores = choice_logits(logits, comps_t, n_t, pair, agent.pair_emb)
    probs = torch.softmax(scores, dim=1)[0].cpu().numpy()
    return probs, float(val[0].item()), float(v_cal[0].item()), opp_aux


@torch.no_grad()
def _eval_blend_opp(
    opp_probs_pol: np.ndarray,
    my_aux_opp: torch.Tensor | None,
    env: ppk_py.Env,
    opp_side: int,
    device: torch.device,
) -> np.ndarray:
    if my_aux_opp is None:
        return opp_probs_pol
    obs_flat = np.frombuffer(env.observation_array(opp_side), dtype=np.float32).copy()
    comps = encode_env_actions(env, opp_side, obs_flat)
    comps_t = torch.from_numpy(comps[None]).to(device)
    n_t = torch.tensor([len(comps)], device=device)
    aux_pad = torch.nn.functional.pad(my_aux_opp, (0, 1))
    scores_aux = choice_logits(aux_pad, comps_t, n_t)[0]
    logp_pol = torch.log(torch.clamp(torch.from_numpy(opp_probs_pol).to(device), min=1e-9))
    logp_aux = torch.log_softmax(scores_aux, dim=0)
    return torch.softmax(0.7 * logp_pol + 0.3 * logp_aux, dim=0).cpu().numpy()


def _find_choice_index(choices: list[str], played: str | None) -> int:
    if played is None:
        return -1
    if played in choices:
        return choices.index(played)
    # Fallback: normalize whitespace
    norm = " ".join(played.split())
    for i, c in enumerate(choices):
        if " ".join(c.split()) == norm:
            return i
    return -1


def analyze_dir(
    replay_dir: Path,
    checkpoint: str = "",
    *,
    value_ckpt: str = "",
    device: str = "cuda",
    loops: int | None = None,
    mc_rollouts: int = 32,
    lead_thresh: float = 0.25,
    show_losses: int = 5,
    seed: int = 1,
    style_only: bool = False,
    cts: bool | None = None,
) -> dict[str, Any]:
    files = sorted(replay_dir.glob("*.json"))
    if not files:
        print(f"No replay JSON files found in {replay_dir}")
        return {}

    agent = val_agent = mc = None
    use_cts = False
    dev = torch.device(device)
    if not style_only:
        check_engine()
        check_structured_engine()
        agent, _ = load_agent(checkpoint, dev)
        val_agent = load_agent(value_ckpt, dev)[0] if value_ckpt else None
        use_cts = bool(getattr(agent, "cts", False)) if cts is None else bool(cts)
        mc = (
            MCRolloutLabeler(
                agent, dev, rollouts=mc_rollouts, threads=8, loops=loops,
                rng=random.Random(seed), cts=use_cts,
            )
            if mc_rollouts > 0
            else None
        )

    battles_summary: list[dict[str, Any]] = []
    fp_ranks_pol: list[int] = []
    fp_ranks_blend: list[int] = []
    fp_ranks_by_cat: dict[str, list[int]] = {}
    our_ranks_pol: list[int] = []
    tp_stats = {"all": [], "win": [], "loss": []}
    tp_mc_stats = {"all": [], "win": [], "loss": []}
    cal_by_phase: dict[str, tuple[list[float], list[float]]] = {
        "early": ([], []),
        "mid": ([], []),
        "late": ([], []),
        "all": ([], []),
    }
    worst_swings: list[dict[str, Any]] = []
    loss_walkthroughs: list[dict[str, Any]] = []
    our_style = MoveStyleCounter()
    opp_style = MoveStyleCounter()
    our_style_win = MoveStyleCounter()
    our_style_loss = MoveStyleCounter()

    for fpath in files:
        blob = json.loads(fpath.read_text(encoding="utf-8"))
        rec = blob.get("record") or {}
        if "seed" not in rec or "choices" not in rec:
            continue
        our_side = int(blob["our_side"])
        opp_side = 1 - our_side
        won = bool(blob["won"])

        p1_team = rec["p1"]["team"] if isinstance(rec["p1"], dict) else rec["p1"]
        p2_team = rec["p2"]["team"] if isinstance(rec["p2"], dict) else rec["p2"]
        env = ppk_py.Env(rec["seed"], p1_team, p2_team)
        our_team = [m["species"] for m in (p1_team if our_side == 0 else p2_team)]
        opp_team = [m["species"] for m in (p2_team if our_side == 0 else p1_team)]

        turns_log: list[dict[str, Any]] = []
        our_tp = opp_tp = ""
        t1_vcal = t1_mc = None
        prev_v = None
        prev_turn_no = 0
        prev_env: ppk_py.Env | None = None
        prev_cts_pair: tuple[SingleEnvCTSTracker, SingleEnvCTSTracker] | None = None
        peak_v = -2.0
        peak_turn = 0
        peak_env: ppk_py.Env | None = None
        peak_cts_pair: tuple[SingleEnvCTSTracker, SingleEnvCTSTracker] | None = None
        min_v = 2.0
        biggest_drop = 0.0
        biggest_drop_turn = 0
        drop_prev_turn = 0
        drop_prev_v: float | None = None
        drop_cur_v: float | None = None
        drop_prev_env: ppk_py.Env | None = None
        drop_cur_env: ppk_py.Env | None = None
        drop_prev_cts_pair: tuple[SingleEnvCTSTracker, SingleEnvCTSTracker] | None = None
        drop_cur_cts_pair: tuple[SingleEnvCTSTracker, SingleEnvCTSTracker] | None = None
        turn_mc_cache: dict[int, float] = {}
        cts_pair = (SingleEnvCTSTracker(), SingleEnvCTSTracker()) if (not style_only and use_cts) else None

        for ch in rec["choices"]:
            c0, c1 = ch.get("p1"), ch.get("p2")
            c_me = c0 if our_side == 0 else c1
            c_opp = c1 if our_side == 0 else c0
            r_me = env.request_state(our_side)
            r_opp = env.request_state(opp_side)

            s_me_masked: StructuredObs | None = None
            s_opp_masked: StructuredObs | None = None
            if cts_pair is not None:
                s0 = cts_pair[0].observe(env, 0)
                s1 = cts_pair[1].observe(env, 1)
                s_me_masked = s0 if our_side == 0 else s1
                s_opp_masked = s1 if our_side == 0 else s0

            if r_me == "move":
                our_style.record_env_choice(env, our_side, c_me)
                if won:
                    our_style_win.record_env_choice(env, our_side, c_me)
                else:
                    our_style_loss.record_env_choice(env, our_side, c_me)
            if r_opp == "move":
                opp_style.record_env_choice(env, opp_side, c_opp)

            if r_me == "teampreview":
                our_tp = c_me or ""
                opp_tp = c_opp or ""
            elif not style_only and agent is not None and r_me == "move" and r_opp == "move":
                my_choices = env.legal_choices(our_side)
                opp_choices = env.legal_choices(opp_side)
                need_world_stats = bool(val_agent is not None and getattr(val_agent, "world_stats", False))
                raw_me = (
                    observe_env_structured(env, our_side, np.frombuffer(env.observation_array(our_side), dtype=np.float32).copy())
                    if need_world_stats else None
                )
                raw_opp = (
                    observe_env_structured(env, opp_side, np.frombuffer(env.observation_array(opp_side), dtype=np.float32).copy())
                    if need_world_stats else None
                )
                my_probs, my_vraw, my_vcal, my_aux = _eval_side(
                    agent, val_agent, env, our_side, dev, loops=loops, need_aux=True,
                    struct_obs=s_me_masked, opp_struct_raw=raw_opp,
                )
                opp_probs_pol, opp_vraw, opp_vcal, _ = _eval_side(
                    agent, val_agent, env, opp_side, dev, loops=loops, need_aux=False,
                    struct_obs=s_opp_masked, opp_struct_raw=raw_me,
                )
                opp_probs_blend = _eval_blend_opp(opp_probs_pol, my_aux, env, opp_side, dev)
                sym_vcal = 0.5 * (my_vcal - opp_vcal)
                sym_vraw = 0.5 * (my_vraw - opp_vraw)

                obs_me = env.observation(our_side)
                turn_no = int(obs_me.get("turn") or 0)
                y_win = 1.0 if won else 0.0
                ph = _phase_bucket(turn_no)
                cal_by_phase[ph][0].append(sym_vcal)
                cal_by_phase[ph][1].append(y_win)
                cal_by_phase["all"][0].append(sym_vcal)
                cal_by_phase["all"][1].append(y_win)
                if turn_no == 1 and t1_vcal is None:
                    t1_vcal = sym_vcal
                    tp_stats["all"].append(t1_vcal)
                    tp_stats["win" if won else "loss"].append(t1_vcal)
                    if mc is not None:
                        z0 = (
                            mc.label(env, cts0=cts_pair[0].snapshot(), cts1=cts_pair[1].snapshot())
                            if cts_pair is not None
                            else mc.label(env)
                        )
                        t1_mc = z0 if our_side == 0 else -z0
                        turn_mc_cache[turn_no] = t1_mc
                        tp_mc_stats["all"].append(t1_mc)
                        tp_mc_stats["win" if won else "loss"].append(t1_mc)

                # Rank our actual choice and Foul Play's actual choice
                my_order = np.argsort(-my_probs)
                my_idx = _find_choice_index(my_choices, c_me)
                my_rank = int(np.where(my_order == my_idx)[0][0]) if my_idx >= 0 else -1
                my_p = float(my_probs[my_idx]) if my_idx >= 0 else 0.0
                if my_rank >= 0:
                    our_ranks_pol.append(my_rank)

                opp_order_pol = np.argsort(-opp_probs_pol)
                opp_order_blend = np.argsort(-opp_probs_blend)
                opp_idx = _find_choice_index(opp_choices, c_opp)
                fp_r_pol = int(np.where(opp_order_pol == opp_idx)[0][0]) if opp_idx >= 0 else -1
                fp_r_blend = int(np.where(opp_order_blend == opp_idx)[0][0]) if opp_idx >= 0 else -1
                fp_p = float(opp_probs_blend[opp_idx]) if opp_idx >= 0 else 0.0
                if fp_r_pol >= 0:
                    fp_ranks_pol.append(fp_r_pol)
                    fp_ranks_blend.append(fp_r_blend)
                    cat = _categorize_choice(c_opp or "")
                    fp_ranks_by_cat.setdefault(cat, []).append(fp_r_blend)

                cur_env_snap = env.clone() if (mc is not None and not won) else None
                cur_cts_snap = (
                    (cts_pair[0].snapshot(), cts_pair[1].snapshot())
                    if (cur_env_snap is not None and cts_pair is not None)
                    else None
                )
                dv = (sym_vcal - prev_v) if prev_v is not None else 0.0
                if prev_v is not None and dv < biggest_drop:
                    biggest_drop = dv
                    biggest_drop_turn = turn_no
                    drop_prev_turn = prev_turn_no
                    drop_prev_v = prev_v
                    drop_cur_v = sym_vcal
                    drop_prev_env = prev_env
                    drop_cur_env = cur_env_snap
                    drop_prev_cts_pair = prev_cts_pair
                    drop_cur_cts_pair = cur_cts_snap
                if sym_vcal > peak_v:
                    peak_v = sym_vcal
                    peak_turn = turn_no
                    peak_env = cur_env_snap
                    peak_cts_pair = cur_cts_snap
                min_v = min(min_v, sym_vcal)

                top3_me = [(my_choices[i], round(float(my_probs[i]), 3)) for i in my_order[:3]]
                top3_opp = [(opp_choices[i], round(float(opp_probs_blend[i]), 3)) for i in opp_order_blend[:3]]

                entry = {
                    "turn": turn_no,
                    "field": _fmt_field(obs_me),
                    "self": _fmt_active(obs_me["self"]),
                    "foe": _fmt_active(obs_me["foe"]),
                    "v_raw": round(sym_vraw, 3),
                    "v_cal": round(sym_vcal, 3),
                    "dv": round(dv, 3),
                    "mc": round(t1_mc, 3) if (turn_no == 1 and t1_mc is not None) else None,
                    "our_choice": c_me,
                    "our_rank": my_rank,
                    "our_prob": round(my_p, 3),
                    "our_top3": top3_me,
                    "fp_choice": c_opp,
                    "fp_n_legal": len(opp_choices),
                    "fp_rank_pol": fp_r_pol,
                    "fp_rank_blend": fp_r_blend,
                    "fp_prob": round(fp_p, 3),
                    "fp_cat": _categorize_choice(c_opp or ""),
                    "fp_top3": top3_opp,
                }
                turns_log.append(entry)
                if prev_v is not None and dv <= -0.25 and not won:
                    worst_swings.append({
                        "battle": blob["battle"],
                        "prev_turn": turns_log[-2],
                        "cur_turn": entry,
                        "dv": dv,
                    })
                prev_v = sym_vcal
                prev_turn_no = turn_no
                prev_env = cur_env_snap
                prev_cts_pair = cur_cts_snap

            env.step(c0, c1)

        peak_mc: float | None = None
        drop_prev_mc: float | None = None
        drop_cur_mc: float | None = None
        if not style_only and mc is not None and not won:
            def _mc_for_turn(
                t_no: int,
                snap: ppk_py.Env | None,
                snap_cts: tuple[SingleEnvCTSTracker, SingleEnvCTSTracker] | None,
                _cache: dict[int, float] = turn_mc_cache,
                _side: int = our_side,
            ) -> float | None:
                if t_no in _cache:
                    return _cache[t_no]
                if snap is None:
                    return None
                z0 = (
                    mc.label(snap, cts0=snap_cts[0], cts1=snap_cts[1])
                    if snap_cts is not None
                    else mc.label(snap)
                )
                val = z0 if _side == 0 else -z0
                _cache[t_no] = val
                return val

            if peak_turn > 0 and peak_env is not None:
                peak_mc = _mc_for_turn(peak_turn, peak_env, peak_cts_pair)
            if biggest_drop < 0.0 and drop_prev_turn > 0 and biggest_drop_turn > 0:
                drop_prev_mc = _mc_for_turn(drop_prev_turn, drop_prev_env, drop_prev_cts_pair)
                drop_cur_mc = _mc_for_turn(biggest_drop_turn, drop_cur_env, drop_cur_cts_pair)

            for t_entry in turns_log:
                t_no = t_entry["turn"]
                if t_no in turn_mc_cache:
                    t_entry["mc"] = round(turn_mc_cache[t_no], 3)

        lead_class = (
            classify_lead_loss(peak_mc, lead_thresh=lead_thresh)
            if (not won and peak_v >= lead_thresh and peak_mc is not None)
            else None
        )

        b_sum = {
            "battle": blob["battle"],
            "won": won,
            "turns": int(blob.get("turns") or len(turns_log)),
            "our_team": our_team,
            "opp_team": opp_team,
            "our_tp": our_tp,
            "opp_tp": opp_tp,
            "t1_vcal": t1_vcal,
            "t1_mc": t1_mc,
            "peak_v": peak_v,
            "peak_turn": peak_turn,
            "peak_mc": peak_mc,
            "lead_class": lead_class,
            "biggest_drop": biggest_drop,
            "biggest_drop_turn": biggest_drop_turn,
            "drop_prev_turn": drop_prev_turn,
            "drop_prev_v": drop_prev_v,
            "drop_cur_v": drop_cur_v,
            "drop_prev_mc": drop_prev_mc,
            "drop_cur_mc": drop_cur_mc,
            "turns_log": turns_log,
        }
        battles_summary.append(b_sum)
        if not won:
            loss_walkthroughs.append(b_sum)

    n_all = len(battles_summary)
    n_win = sum(b["won"] for b in battles_summary)
    n_loss = n_all - n_win
    print(f"\n================ REPLAY FORENSICS ({replay_dir}) ================")
    print(f"Analyzed {n_all} battles: {n_win}W - {n_loss}L ({n_win / max(n_all, 1):.1%})")

    if our_style.turns > 0 or opp_style.turns > 0:
        print("\n--- Move Style Comparison (Ours vs Opponent) ---")
        tbl = format_style_table(our_style, opp_style, ours_label="Ours", opp_label="Opponent")
        if tbl:
            print(tbl)
        if our_style_win.turns > 0 and our_style_loss.turns > 0:
            tbl_wl = format_style_table(our_style_win, our_style_loss, ours_label="Ours(Win)", opp_label="Ours(Loss)")
            if tbl_wl:
                print(tbl_wl)

    if style_only:
        return {
            "battles": n_all,
            "wins": n_win,
            "losses": n_loss,
            "move_style": {
                "ours": our_style.to_dict(),
                "opponent": opp_style.to_dict(),
                "ours_wins": our_style_win.to_dict(),
                "ours_losses": our_style_loss.to_dict(),
            },
        }

    def _mean(xs: list[float]) -> str:
        return f"{float(np.mean(xs)):+.3f} (n={len(xs)})" if xs else "n/a"

    print("\n--- 1. Team Preview / Turn 1 Opening Position ---")
    print(f"  Turn 1 V_cal : ALL={_mean(tp_stats['all'])}  WINS={_mean(tp_stats['win'])}  LOSSES={_mean(tp_stats['loss'])}")
    if tp_mc_stats["all"]:
        print(f"  Turn 1 MC-{mc_rollouts:2d} : ALL={_mean(tp_mc_stats['all'])}  WINS={_mean(tp_mc_stats['win'])}  LOSSES={_mean(tp_mc_stats['loss'])}")
    # Classify losses by how they were lost
    tp_lost = sum(1 for b in loss_walkthroughs if (b["t1_mc"] is not None and b["t1_mc"] <= -lead_thresh))
    lead_losses = [b for b in loss_walkthroughs if b["peak_v"] >= lead_thresh]
    threw_lead = len(lead_losses)
    early_drop = sum(1 for b in loss_walkthroughs if 1 <= b["biggest_drop_turn"] <= 3)
    mid_drop = sum(1 for b in loss_walkthroughs if 4 <= b["biggest_drop_turn"] <= 6)
    late_drop = sum(1 for b in loss_walkthroughs if b["biggest_drop_turn"] >= 7)
    print(f"  Loss profile ({n_loss} losses): T1_MC<={-lead_thresh:+.2f}: {tp_lost}, Peak_V>={lead_thresh:+.2f}: {threw_lead}")
    print(f"  Biggest drop turn: Early(T1-3)={early_drop}, Mid(T4-6)={mid_drop}, Late(T7+)={late_drop}")

    # Lead-Throw Verification (Peak-V MC-R & Biggest-Drop MC-R)
    lead_diag: dict[str, Any] = {
        "lead_thresh": lead_thresh,
        "n_losses": n_loss,
        "n_lead_losses": threw_lead,
        "confirmed_throw": 0,
        "mild_lead": 0,
        "phantom_lead": 0,
        "peak_v_mean": None,
        "peak_mc_mean": None,
        "peak_gap_mean": None,
        "by_peak_phase": {},
        "drop_n": 0,
        "drop_dv_mean": None,
        "drop_dmc_mean": None,
        "drop_pre_gap_mean": None,
        "drop_real_collapse": 0,
        "drop_mirage_correction": 0,
    }
    lead_with_mc = [b for b in lead_losses if b["peak_mc"] is not None]
    if lead_with_mc:
        pvs = [float(b["peak_v"]) for b in lead_with_mc]
        pmcs = [float(b["peak_mc"]) for b in lead_with_mc]
        gaps = [pv - pm for pv, pm in zip(pvs, pmcs)]
        n_conf = sum(1 for b in lead_with_mc if b["lead_class"] == "confirmed_throw")
        n_mild = sum(1 for b in lead_with_mc if b["lead_class"] == "mild_lead")
        n_phan = sum(1 for b in lead_with_mc if b["lead_class"] == "phantom_lead")
        lead_diag.update({
            "confirmed_throw": n_conf,
            "mild_lead": n_mild,
            "phantom_lead": n_phan,
            "peak_v_mean": float(np.mean(pvs)),
            "peak_mc_mean": float(np.mean(pmcs)),
            "peak_gap_mean": float(np.mean(gaps)),
        })
        print(f"\n--- 1b. Peak-Lead Verification (MC-{mc_rollouts} on Losses with Peak_V >= {lead_thresh:+.2f}) ---")
        print(
            f"  n={len(lead_with_mc)}: mean(Peak_V)={np.mean(pvs):+.3f} vs mean(Peak_MC)={np.mean(pmcs):+.3f} "
            f"(overconfidence gap={np.mean(gaps):+.3f})"
        )
        print(
            f"  Breakdown: Confirmed throw (MC>={lead_thresh:+.2f})={n_conf} ({n_conf/len(lead_with_mc):.0%})  |  "
            f"Mild lead (+0.05..{lead_thresh:+.2f})={n_mild} ({n_mild/len(lead_with_mc):.0%})  |  "
            f"Phantom lead (MC<+0.05)={n_phan} ({n_phan/len(lead_with_mc):.0%})"
        )
        for ph_key, ph_label in (("early", "Early peak (T1-3)"), ("mid", "Mid peak (T4-6)"), ("late", "Late peak (T7+)")):
            sub = [b for b in lead_with_mc if _phase_bucket(b["peak_turn"]) == ph_key]
            if not sub:
                continue
            spv = float(np.mean([b["peak_v"] for b in sub]))
            spm = float(np.mean([b["peak_mc"] for b in sub]))
            sc = sum(1 for b in sub if b["lead_class"] == "confirmed_throw")
            sp = sum(1 for b in sub if b["lead_class"] == "phantom_lead")
            lead_diag["by_peak_phase"][ph_key] = {
                "n": len(sub),
                "peak_v_mean": spv,
                "peak_mc_mean": spm,
                "gap_mean": spv - spm,
                "confirmed_throw": sc,
                "phantom_lead": sp,
            }
            print(
                f"    {ph_label:18s} n={len(sub):3d}: mean(V)={spv:+.3f}  mean(MC)={spm:+.3f}  "
                f"gap={spv - spm:+.3f}  (confirmed={sc}, phantom={sp})"
            )

    drop_with_mc = [
        b for b in loss_walkthroughs
        if b["drop_prev_mc"] is not None and b["drop_cur_mc"] is not None and b["drop_prev_v"] is not None
    ]
    if drop_with_mc:
        dvs = [float(b["biggest_drop"]) for b in drop_with_mc]
        dmcs = [float(b["drop_cur_mc"]) - float(b["drop_prev_mc"]) for b in drop_with_mc]
        pre_gaps = [float(b["drop_prev_v"]) - float(b["drop_prev_mc"]) for b in drop_with_mc]
        n_real = sum(1 for d in dmcs if d <= -0.20)
        n_mirage = sum(1 for dv_i, dm_i in zip(dvs, dmcs) if dv_i <= -0.20 and dm_i > -0.10)
        lead_diag.update({
            "drop_n": len(drop_with_mc),
            "drop_dv_mean": float(np.mean(dvs)),
            "drop_dmc_mean": float(np.mean(dmcs)),
            "drop_pre_gap_mean": float(np.mean(pre_gaps)),
            "drop_real_collapse": n_real,
            "drop_mirage_correction": n_mirage,
        })
        print(f"  Biggest-drop turn MC check (n={len(drop_with_mc)}):")
        print(
            f"    mean(ΔV)={np.mean(dvs):+.3f} vs mean(ΔMC)={np.mean(dmcs):+.3f}  |  "
            f"pre-drop (V - MC)={np.mean(pre_gaps):+.3f}  |  "
            f"real collapse(ΔMC<=-0.20)={n_real}  mirage correction(ΔV<=-0.20,ΔMC>-0.10)={n_mirage}"
        )

    # Phase-bucketed & confidence-bucketed value calibration
    phase_cal = {
        ph: compute_calibration_stats(vs, ys, lead_thresh=lead_thresh)
        for ph, (vs, ys) in cal_by_phase.items()
    }
    conf_all = compute_confidence_buckets(*cal_by_phase["all"])
    conf_early = compute_confidence_buckets(*cal_by_phase["early"])
    if phase_cal["all"]["n"] > 0:
        print("\n--- 1c. Value Calibration by Game Phase (positive bias = overconfident) ---")
        print(
            f"  {'Phase':12s} {'n':>5s}  {'mean_V':>7s}  {'pred_WR':>7s}  {'act_WR':>7s}  {'bias':>7s}  "
            f"{'BCE':>6s}  {'Brier':>6s}  |  {'V>=' + f'{lead_thresh:+.2f}':>8s} {'pred':>6s} {'act':>6s} {'bias':>7s}"
        )
        for ph_key, ph_label in (("early", "Early T1-3"), ("mid", "Mid   T4-6"), ("late", "Late  T7+"), ("all", "All Turns")):
            st = phase_cal[ph_key]
            if st["n"] == 0:
                continue
            if st["lead_n"] > 0:
                lead_str = (
                    f"{st['lead_n']:>8d} {st['lead_pred_wr']:>6.1%} {st['lead_actual_wr']:>6.1%} "
                    f"{st['lead_bias']:>+7.1%}"
                )
            else:
                lead_str = f"{0:>8d} {'n/a':>6s} {'n/a':>6s} {'n/a':>7s}"
            print(
                f"  {ph_label:12s} {st['n']:>5d}  {st['mean_v']:>+7.3f}  {st['pred_wr']:>7.1%}  "
                f"{st['actual_wr']:>7.1%}  {st['bias']:>+7.1%}  {st['bce']:>6.3f}  {st['brier']:>6.3f}  |  {lead_str}"
            )
        print("  Confidence buckets — Early (T1-3) vs All turns:")
        print(
            f"  {'Bucket':16s} | {'Early n':>7s} {'pred':>6s} {'act':>6s} {'bias':>7s} | "
            f"{'All n':>6s} {'pred':>6s} {'act':>6s} {'bias':>7s} {'BCE':>6s}"
        )
        for be, ba in zip(conf_early, conf_all):
            e_str = (
                f"{be['n']:>7d} {be['pred_wr']:>6.1%} {be['actual_wr']:>6.1%} {be['bias']:>+7.1%}"
                if be["n"] > 0
                else f"{0:>7d} {'n/a':>6s} {'n/a':>6s} {'n/a':>7s}"
            )
            a_str = (
                f"{ba['n']:>6d} {ba['pred_wr']:>6.1%} {ba['actual_wr']:>6.1%} {ba['bias']:>+7.1%} {ba['bce']:>6.3f}"
                if ba["n"] > 0
                else f"{0:>6d} {'n/a':>6s} {'n/a':>6s} {'n/a':>7s} {'n/a':>6s}"
            )
            print(f"  {ba['label']:16s} | {e_str} | {a_str}")

    print("\n--- 2. Foul Play Move Predictability & K_opp Coverage ---")
    rp = np.array(fp_ranks_pol)
    rb = np.array(fp_ranks_blend)
    if len(rp):
        for label, arr in (("Policy", rp), ("Blend ", rb)):
            recalls = "  ".join(f"Top-{k}:{np.mean(arr < k):.1%}" for k in (1, 5, 8, 10, 14, 20))
            print(f"  {label} (n={len(arr):3d}): {recalls}  |  median_rank={np.median(arr):.1f}  miss>=14={np.mean(arr >= 14):.1%}")
        print("  By Foul Play move category (Blend rank):")
        for cat, rs in sorted(fp_ranks_by_cat.items(), key=lambda kv: -len(kv[1])):
            a = np.array(rs)
            print(f"    {cat:18s} n={len(a):3d} ({len(a)/len(rb):4.1%}): Top-1={np.mean(a<1):5.1%}  Top-10={np.mean(a<10):5.1%}  Top-14={np.mean(a<14):5.1%}  med={np.median(a):4.1f}")

    if our_ranks_pol:
        oa = np.array(our_ranks_pol)
        print("\n--- 3. Our Move Distribution (Policy Rank of Chosen Move) ---")
        print(
            f"  n={len(oa):3d}: Rank-0(top1)={np.mean(oa==0):.1%}  Top-3={np.mean(oa<3):.1%}  "
            f"Top-8={np.mean(oa<8):.1%}  Override(!=0)={np.mean(oa>0):.1%}  median={np.median(oa):.1f}"
        )

    # Show biggest negative swings in losses (did Foul Play play a move outside K_opp=14? Did we override #1?)
    worst_swings.sort(key=lambda x: x["dv"])
    print(f"\n--- 4. Top Turning-Point Blunder/Shock Turns in Losses (ΔV <= -0.25, total={len(worst_swings)}) ---")
    if worst_swings:
        miss14_on_swing = np.mean([w["prev_turn"]["fp_rank_blend"] >= 14 for w in worst_swings])
        ovr_on_swing = np.mean([w["prev_turn"]["our_rank"] > 0 for w in worst_swings])
        print(f"  On turning points: FP missed K_opp=14: {miss14_on_swing:.1%} | Our choice overrode raw #1: {ovr_on_swing:.1%}")
        for w in worst_swings[:10]:
            pt = w["prev_turn"]
            ct = w["cur_turn"]
            mc_pair = (
                f" [MC:{pt['mc']:+.2f}->{ct['mc']:+.2f}, ΔMC={ct['mc'] - pt['mc']:+.2f}]"
                if (pt.get("mc") is not None and ct.get("mc") is not None)
                else ""
            )
            print(
                f"  {w['battle']} T{pt['turn']}->T{ct['turn']} ΔV={w['dv']:+.2f} ({pt['v_cal']:+.2f}->{ct['v_cal']:+.2f}){mc_pair}: "
                f"WE='{pt['our_choice']}' (r#{pt['our_rank']}, p={pt['our_prob']:.2f}; #1='{pt['our_top3'][0][0]}') | "
                f"FP='{pt['fp_choice']}' (r#{pt['fp_rank_blend']}/{pt['fp_n_legal']}, {pt['fp_cat']})"
            )

    # Detailed walkthrough of representative losses (pick mix of threw-lead + worst-swing + T1 deficit)
    print(f"\n--- 5. Detailed Walkthrough of {min(show_losses, len(loss_walkthroughs))} Loss Replays ---")
    # Sort losses by peak_v descending (most painful thrown / winnable games first!)
    ordered_losses = sorted(loss_walkthroughs, key=lambda b: -(b["peak_v"]))
    for b in ordered_losses[:show_losses]:
        t1_s = f"V_cal={b['t1_vcal']:+.2f}" if b["t1_vcal"] is not None else ""
        mc_s = f", MC{mc_rollouts}={b['t1_mc']:+.2f}" if b["t1_mc"] is not None else ""
        pk_mc_s = f" (MC={b['peak_mc']:+.2f})" if b["peak_mc"] is not None else ""
        cls_tag = f" [{b['lead_class'].upper()}]" if b["lead_class"] else ""
        print(
            f"\n=== LOSS {b['battle']} ({b['turns']} turns, {t1_s}{mc_s}, "
            f"peak_V={b['peak_v']:+.2f}@T{b['peak_turn']}{pk_mc_s}){cls_tag} ==="
        )
        print(f"  OUR TEAM: {', '.join(b['our_team'])}  | TP: {b['our_tp']}")
        print(f"  FP  TEAM: {', '.join(b['opp_team'])}  | TP: {b['opp_tp']}")
        for t in b["turns_log"]:
            tags = []
            if t["turn"] == b["peak_turn"]:
                tags.append("PEAK")
            if t["dv"] <= -0.25:
                tags.append("BIG DROP")
            flag = f"  <-- {', '.join(tags)}" if tags else ""
            mc_t = f" MC={t['mc']:+.2f}" if t.get("mc") is not None else ""
            print(
                f"  T{t['turn']:2d} V={t['v_cal']:+.2f} (Δ{t['dv']:+.2f}){mc_t} [{t['field']}] | "
                f"ME {t['self']} vs FP {t['foe']}{flag}"
            )
            print(
                f"      ME played: {t['our_choice']} (raw r#{t['our_rank']} p={t['our_prob']:.2f}; raw#1={t['our_top3'][0][0]} p={t['our_top3'][0][1]:.2f})"
            )
            print(
                f"      FP played: {t['fp_choice']} (blend r#{t['fp_rank_blend']}/{t['fp_n_legal']} p={t['fp_prob']:.2f} [{t['fp_cat']}]; pred#1={t['fp_top3'][0][0]})"
            )

    return {
        "battles": n_all,
        "wins": n_win,
        "losses": n_loss,
        "calibration": {
            "by_phase": phase_cal,
            "confidence_all": conf_all,
            "confidence_early": conf_early,
        },
        "lead_diagnosis": lead_diag,
        "move_style": {
            "ours": our_style.to_dict(),
            "opponent": opp_style.to_dict(),
            "ours_wins": our_style_win.to_dict(),
            "ours_losses": our_style_loss.to_dict(),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("replay_dir", help="path to directory containing saved replay JSONs (e.g. runs/.../replays)")
    ap.add_argument("--checkpoint", default="runs/xformer-exp-002/latest.pt")
    ap.add_argument("--value-ckpt", default="")
    ap.add_argument("--loops", type=int, default=0, help="override transformer recurrence loops (0 = checkpoint default)")
    ap.add_argument("--cts", action=argparse.BooleanOptionalAction, default=None,
                    help="override Closed Team Sheet masking (default: auto-detect from checkpoint)")
    ap.add_argument("--mc-rollouts", type=int, default=32)
    ap.add_argument("--lead-thresh", type=float, default=0.25,
                    help="V_cal / MC threshold for classifying a winning lead (default: 0.25)")
    ap.add_argument("--show-losses", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--style-only", action="store_true",
                    help="skip loading checkpoints/MC rollouts and only compute side-by-side move-style metrics")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    analyze_dir(
        Path(args.replay_dir),
        args.checkpoint,
        value_ckpt=args.value_ckpt,
        device=args.device,
        loops=args.loops or None,
        mc_rollouts=args.mc_rollouts,
        lead_thresh=args.lead_thresh,
        show_losses=args.show_losses,
        seed=args.seed,
        style_only=args.style_only,
        cts=args.cts,
    )


if __name__ == "__main__":
    main()
