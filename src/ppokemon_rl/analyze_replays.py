"""Forensic analyzer for saved deterministic Showdown `replays/*.json` (`ppk-showdown --save-replays`).

Replays every battle identically in `ppk_py.Env` and diagnoses:
1. **Team Preview / Turn 1 edge:** mean Turn 1 `V_hat` and unbiased `MC-32` win expectation.
2. **Opponent move predictability & `K_opp` coverage:** where our `policy` and `blend` rank
   Foul Play's actual committed choices (Top-1/5/10/14/20 recall, broken down by Protect,
   Switch, Double-Switch, and Attack turns).
3. **Where losses happen:** Turn 1 lead deficit vs Early (T1-T3) vs Mid (T4-T6) vs Endgame (T7+),
   plus biggest negative `ΔV` swings and whether search overrode raw `#1`.
4. **Readable turn-by-turn walkthroughs** of representative losses (teams, leads, active HP%,
   field conditions, both sides' choices, policy ranks, and value trajectory).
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
from .features import check_engine
from .structured import StructuredObs, check_structured_engine, observe_env_structured
from .value_ft import MCRolloutLabeler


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
) -> tuple[np.ndarray, float, float, torch.Tensor | None]:
    obs_flat = np.frombuffer(env.observation_array(side), dtype=np.float32).copy()
    comps = encode_env_actions(env, side, obs_flat)
    s_obs = observe_env_structured(env, side, obs_flat)
    obs_t = StructuredObs.stack([s_obs]).to(device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        if need_aux and getattr(agent, "aux", None) and "opp" in agent.aux:
            logits, val, pair, aux_out = agent(obs_t, aux=True, loops=loops)
            opp_aux = aux_out["opp"].float()
        else:
            logits, val, pair = agent(obs_t, aux=False, loops=loops)
            opp_aux = None
        v_cal = val_agent(obs_t, aux=False, loops=loops)[1] if val_agent is not None else val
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
    checkpoint: str,
    *,
    value_ckpt: str = "",
    device: str = "cuda",
    loops: int | None = None,
    mc_rollouts: int = 32,
    show_losses: int = 5,
    seed: int = 1,
) -> None:
    check_engine()
    check_structured_engine()
    dev = torch.device(device)
    agent, _ = load_agent(checkpoint, dev)
    val_agent = load_agent(value_ckpt, dev)[0] if value_ckpt else None
    mc = (
        MCRolloutLabeler(agent, dev, rollouts=mc_rollouts, threads=8, loops=loops, rng=random.Random(seed))
        if mc_rollouts > 0
        else None
    )

    files = sorted(replay_dir.glob("*.json"))
    if not files:
        print(f"No replay JSON files found in {replay_dir}")
        return

    battles_summary: list[dict[str, Any]] = []
    fp_ranks_pol: list[int] = []
    fp_ranks_blend: list[int] = []
    fp_ranks_by_cat: dict[str, list[int]] = {}
    our_ranks_pol: list[int] = []
    tp_stats = {"all": [], "win": [], "loss": []}
    tp_mc_stats = {"all": [], "win": [], "loss": []}
    worst_swings: list[dict[str, Any]] = []
    loss_walkthroughs: list[dict[str, Any]] = []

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
        peak_v = -2.0
        min_v = 2.0
        biggest_drop = 0.0
        biggest_drop_turn = 0

        for step_idx, ch in enumerate(rec["choices"]):
            c0, c1 = ch.get("p1"), ch.get("p2")
            c_me = c0 if our_side == 0 else c1
            c_opp = c1 if our_side == 0 else c0
            r_me = env.request_state(our_side)
            r_opp = env.request_state(opp_side)

            if r_me == "teampreview":
                our_tp = c_me or ""
                opp_tp = c_opp or ""
            elif r_me == "move" and r_opp == "move":
                my_choices = env.legal_choices(our_side)
                opp_choices = env.legal_choices(opp_side)
                my_probs, my_vraw, my_vcal, my_aux = _eval_side(
                    agent, val_agent, env, our_side, dev, loops=loops, need_aux=True,
                )
                opp_probs_pol, opp_vraw, opp_vcal, _ = _eval_side(
                    agent, val_agent, env, opp_side, dev, loops=loops, need_aux=False,
                )
                opp_probs_blend = _eval_blend_opp(opp_probs_pol, my_aux, env, opp_side, dev)
                sym_vcal = 0.5 * (my_vcal - opp_vcal)
                sym_vraw = 0.5 * (my_vraw - opp_vraw)

                obs_me = env.observation(our_side)
                turn_no = int(obs_me.get("turn") or 0)
                if turn_no == 1 and t1_vcal is None:
                    t1_vcal = sym_vcal
                    tp_stats["all"].append(t1_vcal)
                    tp_stats["win" if won else "loss"].append(t1_vcal)
                    if mc is not None:
                        z0 = mc.label(env)
                        t1_mc = z0 if our_side == 0 else -z0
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

                dv = (sym_vcal - prev_v) if prev_v is not None else 0.0
                if prev_v is not None and dv < biggest_drop:
                    biggest_drop = dv
                    biggest_drop_turn = turn_no
                peak_v = max(peak_v, sym_vcal)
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

            env.step(c0, c1)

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
            "biggest_drop": biggest_drop,
            "biggest_drop_turn": biggest_drop_turn,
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

    def _mean(xs: list[float]) -> str:
        return f"{float(np.mean(xs)):+.3f} (n={len(xs)})" if xs else "n/a"

    print("\n--- 1. Team Preview / Turn 1 Opening Position ---")
    print(f"  Turn 1 V_cal : ALL={_mean(tp_stats['all'])}  WINS={_mean(tp_stats['win'])}  LOSSES={_mean(tp_stats['loss'])}")
    if tp_mc_stats["all"]:
        print(f"  Turn 1 MC-{mc_rollouts:2d} : ALL={_mean(tp_mc_stats['all'])}  WINS={_mean(tp_mc_stats['win'])}  LOSSES={_mean(tp_mc_stats['loss'])}")
    # Classify losses by how they were lost
    tp_lost = sum(1 for b in loss_walkthroughs if (b["t1_mc"] is not None and b["t1_mc"] <= -0.25))
    threw_lead = sum(1 for b in loss_walkthroughs if b["peak_v"] >= 0.25)
    early_drop = sum(1 for b in loss_walkthroughs if 1 <= b["biggest_drop_turn"] <= 3)
    mid_drop = sum(1 for b in loss_walkthroughs if 4 <= b["biggest_drop_turn"] <= 6)
    late_drop = sum(1 for b in loss_walkthroughs if b["biggest_drop_turn"] >= 7)
    print(f"  Loss profile ({n_loss} losses): T1_MC<=-0.25: {tp_lost}, Peak_V>=+0.25 (threw winning pos): {threw_lead}")
    print(f"  Biggest drop turn: Early(T1-3)={early_drop}, Mid(T4-6)={mid_drop}, Late(T7+)={late_drop}")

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
            print(
                f"  {w['battle']} T{pt['turn']}->T{ct['turn']} ΔV={w['dv']:+.2f} ({pt['v_cal']:+.2f}->{ct['v_cal']:+.2f}): "
                f"WE='{pt['our_choice']}' (r#{pt['our_rank']}, p={pt['our_prob']:.2f}; #1='{pt['our_top3'][0][0]}') | "
                f"FP='{pt['fp_choice']}' (r#{pt['fp_rank_blend']}/{pt['fp_n_legal']}, {pt['fp_cat']})"
            )

    # Detailed walkthrough of representative losses (pick mix of threw-lead + worst-swing + T1 deficit)
    print(f"\n--- 5. Detailed Walkthrough of {min(show_losses, len(loss_walkthroughs))} Loss Replays ---")
    # Sort losses by peak_v descending (most painful thrown / winnable games first!)
    ordered_losses = sorted(loss_walkthroughs, key=lambda b: -(b["peak_v"]))
    for b in ordered_losses[:show_losses]:
        t1_s = f"V_cal={b['t1_vcal']:+.2f}" if b["t1_vcal"] is not None else ""
        mc_s = f", MC32={b['t1_mc']:+.2f}" if b["t1_mc"] is not None else ""
        print(f"\n=== LOSS {b['battle']} ({b['turns']} turns, {t1_s}{mc_s}, peak_V={b['peak_v']:+.2f}) ===")
        print(f"  OUR TEAM: {', '.join(b['our_team'])}  | TP: {b['our_tp']}")
        print(f"  FP  TEAM: {', '.join(b['opp_team'])}  | TP: {b['opp_tp']}")
        for t in b["turns_log"]:
            flag = "  <-- BIG DROP" if t["dv"] <= -0.25 else ""
            print(
                f"  T{t['turn']:2d} V={t['v_cal']:+.2f} (Δ{t['dv']:+.2f}) [{t['field']}] | "
                f"ME {t['self']} vs FP {t['foe']}{flag}"
            )
            print(
                f"      ME played: {t['our_choice']} (raw r#{t['our_rank']} p={t['our_prob']:.2f}; raw#1={t['our_top3'][0][0]} p={t['our_top3'][0][1]:.2f})"
            )
            print(
                f"      FP played: {t['fp_choice']} (blend r#{t['fp_rank_blend']}/{t['fp_n_legal']} p={t['fp_prob']:.2f} [{t['fp_cat']}]; pred#1={t['fp_top3'][0][0]})"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("replay_dir", help="path to directory containing saved replay JSONs (e.g. runs/.../replays)")
    ap.add_argument("--checkpoint", default="runs/xformer-exp-002/latest.pt")
    ap.add_argument("--value-ckpt", default="")
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--mc-rollouts", type=int, default=32)
    ap.add_argument("--show-losses", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    analyze_dir(
        Path(args.replay_dir),
        args.checkpoint,
        value_ckpt=args.value_ckpt,
        device=args.device,
        loops=args.loops or None,
        mc_rollouts=args.mc_rollouts,
        show_losses=args.show_losses,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
