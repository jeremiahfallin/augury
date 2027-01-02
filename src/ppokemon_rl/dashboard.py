"""Lightweight read-only training dashboard for Augur (`ppokemon-rl`).

    uv run ppk-dash                                # http://127.0.0.1:8019 reading ./runs
    uv run ppk-dash --host 0.0.0.0 --port 8019     # LAN-accessible (e.g. via server/dashboard.sh)

Reads `runs/<run>/config.json`, `metrics.jsonl`, `train.log`, `panics.jsonl`, and Showdown
benchmark `summary.json` files directly from disk with mtime/size caching and zero external
Python dependencies. Optionally queries `nvidia-smi` for GPU utilization, VRAM, and compute
process breakdown.
"""

import argparse
import json
import math
import statistics
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

# Keep dashboard.py 100% stdlib-only (runs in lightweight container without numpy/torch).
STYLE_SERIES_KEYS: tuple[str, ...] = (
    "style_attack",
    "style_protect",
    "style_boost",
    "style_support",
    "style_switch",
    "style_protect_avail",
    "style_boost_avail",
    "style_support_avail",
    "style_switch_avail",
    "style_mega_avail",
    "style_spread",
    "style_focus_fire",
    "style_double_protect",
    "style_double_switch",
    "style_fake_out_avail",
    "style_pivot_avail",
)

PROJECT_DIR = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_DIR / "docs"
HTML_PATH = Path(__file__).with_name("dashboard.html")
RUNNING_WINDOW_S = 180.0  # consider a run active if metrics.jsonl updated within 3 minutes

DISCORD_DOCS: tuple[tuple[str, str, str, str], ...] = (
    (
        "backlog",
        "Unimplemented Backlog",
        "DISCORD_BACKLOG.md",
        "20 remaining prioritized ideas from the pkmn.ai Discord logs",
    ),
    (
        "ideas",
        "Original Discord Ideas",
        "DISCORD_IDEAS.md",
        "Initial Dec 7 synthesis of the pkmn.ai Discord logs",
    ),
)
DISCORD_DOC_MAP = {doc_id: (title, filename, subtitle) for doc_id, title, filename, subtitle in DISCORD_DOCS}

SERIES_KEYS = (
    "update",
    "chunk",
    "total_decisions",
    "elapsed_s",
    "lr",
    "decisions",
    "battles",
    "mean_turns",
    "midgame_share",
    "midgame_rare_share",
    "decision_limit",
    "collect_s",
    "train_s",
    "eval_s",
    "wf_sim_s",
    "wf_encode_s",
    "wf_learner_s",
    "wf_league_s",
    "wf_rollout_s",
    "wf_prep_s",
    "wf_grad_s",
    "ht_kept_frac",
    "epochs",
    "policy_loss",
    "value_loss",
    "val_bce",
    "priv_vloss",
    "priv_evar",
    "priv_val_bce",
    "entropy",
    "preview_entropy",
    "battle_entropy",
    "approx_kl",
    "preview_approx_kl",
    "magnet_kl",
    "preview_magnet_kl",
    "battle_magnet_kl",
    "magnet_coef",
    "floor_kl",
    "spec_kl",
    "spec_kl_coef",
    "spec_frac",
    "clip_frac",
    "explained_var",
    "train_win_rate",
    "vs_random",
    "vs_maxbp",
    "vs_heuristic",
    "vs_heuristic_vgc",
    "vs_previous",
    "vs_anchor",
    "vs_heuristic_random",
    "vs_base",
    "vs_base_ci95",
    "victim_base_wr",
    "shaping_scale",
    "perish_songs",
    "perish_kos",
    "vs_teacher",
    "vs_heur",
    "kl",
    "val_mse",
    "top1_agree",
    "opp_acc",
    "aux_opp",
    "aux_opp_acc",
    "aux_foe_item_acc",
    "aux_foe_ability_acc",
    "aux_foe_moves_r4",
    "aux_hp",
    "aux_faint",
    "aux_turns",
    "aux_weather",
    "aux_terrain",
    "league_size",
    "league_active",
    "league_hardest_win_rate",
    "main_vs_specialists",
    "elo",
    "elo_ci95",
    "exploiter_cycle",
    "exploiter_level",
    "exploiter_cur_wr",
    "exploiter_live_wr",
    "exploiter_archived",
    "main_vs_exploiters",
    "exploiter_s",
    "tourney_s",
    "panics",
    *STYLE_SERIES_KEYS,
)

# Metrics where we compute peak (best) and recent trend for quick health assessment.
PEAK_KEYS_HIGH = (
    "elo",
    "vs_anchor",
    "vs_heuristic_vgc",
    "vs_heuristic",
    "vs_heuristic_random",
    "vs_maxbp",
    "vs_random",
    "vs_base",
    "vs_teacher",
    "vs_heur",
    "top1_agree",
    "explained_var",
    "aux_opp_acc",
    "aux_foe_item_acc",
    "aux_foe_ability_acc",
    "aux_foe_moves_r4",
)

PEAK_KEYS_LOW = (
    "kl",
    "val_mse",
    "value_loss",
)


def _clean_num(val: Any) -> int | float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    return None


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
        return int(f) if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _tail_lines(path: Path, n: int = 40) -> list[str]:
    if not path.is_file():
        return []
    try:
        # Read at most the last 64 KiB so huge logs stay instant.
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > 65536:
                f.seek(size - 65536)
            raw = f.read().decode("utf-8", errors="replace")
        lines = raw.splitlines()
        return lines[-n:]
    except OSError:
        return []


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    try:
        with path.open("rb") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def _non_null_pairs(
    steps: list[int | float | None], vals: list[int | float | None]
) -> list[tuple[int | float, float]]:
    out: list[tuple[int | float, float]] = []
    for i, v in enumerate(vals):
        if v is not None:
            s = steps[i] if i < len(steps) and steps[i] is not None else i + 1
            out.append((s, float(v)))
    return out


def _recent_median(vals: list[int | float | None], window: int = 5) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    return float(statistics.median(clean[-window:]))


def _series_trend(pairs: list[tuple[int | float, float]]) -> float | None:
    n = len(pairs)
    if n < 2:
        return None
    ys = [y for _, y in pairs]
    if n > 20:
        cur = float(statistics.median(ys[-5:]))
        prev_slice = ys[-15:-5] if n >= 15 else ys[:-5]
        prev = float(statistics.median(prev_slice))
        return cur - prev
    if n >= 4:
        cur = float(statistics.mean(ys[-2:]))
        prev_slice = ys[-min(n, 5):-2]
        prev = float(statistics.mean(prev_slice))
        return cur - prev
    return ys[-1] - ys[0]


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _fmt_signed_pct(v: float) -> str:
    return f"{v * 100:+.1f}pp"


def detect_run_kind(cfg: dict[str, Any], series: dict[str, list[int | float | None]]) -> str:
    if cfg.get("chunks") is not None or any(v is not None for v in series.get("vs_teacher", [])):
        return "distill"
    if any(v is not None for v in series.get("chunk", [])) and not any(
        v is not None for v in series.get("explained_var", [])
    ):
        return "distill"
    if cfg.get("archetype") or any(v is not None for v in series.get("vs_base", [])):
        return "specialist"
    return "ppo"


def assess_run_health(
    cfg: dict[str, Any],
    series: dict[str, list[int | float | None]],
    latest: dict[str, int | float | None],
    rows: int,
    panics: int,
) -> dict[str, Any]:
    """Compute human-scannable health checks, peaks, and trends for a training run."""
    run_kind = detect_run_kind(cfg, series)
    steps = series.get("update") or []

    best: dict[str, dict[str, Any]] = {}
    trends: dict[str, float] = {}
    for k in PEAK_KEYS_HIGH:
        pairs = _non_null_pairs(steps, series.get(k, []))
        if pairs:
            step_b, val_b = max(pairs, key=lambda p: p[1])
            best[k] = {"val": val_b, "update": step_b}
            tr = _series_trend(pairs)
            if tr is not None:
                trends[k] = tr
    for k in PEAK_KEYS_LOW:
        pairs = _non_null_pairs(steps, series.get(k, []))
        if pairs:
            step_b, val_b = min(pairs, key=lambda p: p[1])
            best[k] = {"val": val_b, "update": step_b}
            tr = _series_trend(pairs)
            if tr is not None:
                trends[k] = tr

    checks: list[dict[str, Any]] = []

    if rows == 0:
        return {
            "kind": run_kind,
            "level": "warmup",
            "headline": "Starting — no metrics recorded yet",
            "primary_metric": None,
            "checks": [],
            "best": best,
            "trends": trends,
        }

    # 1. Strength / Progress check (picks strongest available benchmark for this run kind)
    if run_kind == "distill":
        primary_candidates = (
            ("vs_teacher", "vs Teacher", "pct"),
            ("vs_heur", "vs Heuristic", "pct"),
            ("top1_agree", "Top-1 Agree", "pct"),
        )
    elif run_kind == "specialist":
        primary_candidates = (
            ("vs_base", "vs Base", "pct"),
            ("victim_base_wr", "Train vs Base", "pct"),
        )
    else:
        primary_candidates = (
            ("elo", "Elo", "elo"),
            ("vs_anchor", "vs Anchor", "pct"),
            ("vs_heuristic_vgc", "vs Heur (VGC)", "pct"),
            ("vs_heuristic", "vs Heuristic", "pct"),
            ("vs_maxbp", "vs MaxBP", "pct"),
            ("vs_random", "vs Random", "pct"),
        )

    primary_key: str | None = None
    primary_label = ""
    primary_fmt = "pct"
    primary_pairs: list[tuple[int | float, float]] = []
    # Prefer a benchmark with >= 2 points so we can judge trend; fall back to any 1-point benchmark.
    for key, lbl, fmt in primary_candidates:
        pairs = _non_null_pairs(steps, series.get(key, []))
        if len(pairs) >= 2:
            primary_key, primary_label, primary_fmt, primary_pairs = key, lbl, fmt, pairs
            break
    if primary_key is None:
        for key, lbl, fmt in primary_candidates:
            pairs = _non_null_pairs(steps, series.get(key, []))
            if pairs:
                primary_key, primary_label, primary_fmt, primary_pairs = key, lbl, fmt, pairs
                break

    if primary_key is None:
        checks.append({
            "id": "strength",
            "label": "Strength",
            "status": "info",
            "value": "Pending eval",
            "detail": "Waiting for the first evaluation checkpoint.",
            "group": "eval",
            "metric": "vs_heuristic",
        })
    elif len(primary_pairs) == 1:
        val = primary_pairs[0][1]
        v_str = f"{round(val)}" if primary_fmt == "elo" else _fmt_pct(val)
        checks.append({
            "id": "strength",
            "label": primary_label,
            "status": "info",
            "value": v_str,
            "detail": f"First {primary_label} eval recorded ({v_str}); need 2+ evals for trend.",
            "group": "eval",
            "metric": primary_key,
        })
    else:
        ys = [y for _, y in primary_pairs]
        cur_val = ys[-1]
        recent_val = float(statistics.mean(ys[-2:])) if len(ys) >= 3 else cur_val
        peak_val = max(ys)
        drop = peak_val - recent_val
        delta = _series_trend(primary_pairs) or 0.0

        if primary_fmt == "elo":
            v_str = f"{round(cur_val)} ({delta:+.0f})"
            if drop > 45 and delta < -15:
                st, det = "bad", f"Elo dropped {drop:.0f} below peak ({peak_val:.0f})."
            elif drop > 25:
                st, det = "warn", f"Elo {drop:.0f} below peak ({peak_val:.0f}); watch for regression."
            elif delta >= 8:
                st, det = "good", f"Climbing steadily (peak {peak_val:.0f})."
            else:
                st, det = "good", f"Holding near peak ({peak_val:.0f})."
        else:
            v_str = f"{_fmt_pct(cur_val)} ({_fmt_signed_pct(delta)})"
            if drop > 0.07 and delta < -0.02:
                st, det = "bad", f"{primary_label} dropped {_fmt_pct(drop)} below peak ({_fmt_pct(peak_val)})."
            elif drop > 0.04:
                st, det = "warn", f"{primary_label} is {_fmt_pct(drop)} below peak ({_fmt_pct(peak_val)})."
            elif delta >= 0.015:
                st, det = "good", f"{primary_label} climbing (peak {_fmt_pct(peak_val)})."
            else:
                st, det = "good", f"{primary_label} holding near peak ({_fmt_pct(peak_val)})."

        # Extra check: if vs_previous is consistently below 44% across last 2 evals, flag drift.
        prev_pairs = _non_null_pairs(steps, series.get("vs_previous", []))
        if len(prev_pairs) >= 2 and st == "good":
            prev_recent = float(statistics.mean(y for _, y in prev_pairs[-2:]))
            if prev_recent < 0.44:
                st = "warn"
                det += f" Recent vs_previous is low ({_fmt_pct(prev_recent)})."

        checks.append({
            "id": "strength",
            "label": primary_label,
            "status": st,
            "value": v_str,
            "detail": det,
            "group": "eval",
            "metric": primary_key,
        })

    # 2. Optimization / Diagnostics checks
    if run_kind == "distill":
        top1 = _recent_median(series.get("top1_agree", []), 3)
        kl = _recent_median(series.get("kl", []), 3)
        if top1 is not None or kl is not None:
            kl_pairs = _non_null_pairs(steps, series.get("kl", []))
            kl_tr = _series_trend(kl_pairs) if len(kl_pairs) >= 2 else None
            val_bits = []
            if top1 is not None:
                val_bits.append(f"top1 {_fmt_pct(top1)}")
            if kl is not None:
                val_bits.append(f"KL {kl:.3f}")
            if kl_tr is not None and kl_tr > 0.15:
                st, det = "warn", f"Distillation KL rising ({kl_tr:+.3f}); check DAgger switch or LR."
            elif top1 is not None and rows >= 5 and top1 < 0.35:
                st, det = "warn", f"Low top-1 teacher agreement ({_fmt_pct(top1)})."
            else:
                st, det = "good", "Student tracking teacher policy cleanly."
            checks.append({
                "id": "distill",
                "label": "Distill Fit",
                "status": st,
                "value": " · ".join(val_bits),
                "detail": det,
                "group": "ppo",
                "metric": "top1_agree",
            })
    else:
        # Critic / Explained Variance
        ev = _recent_median(series.get("explained_var", []), 5)
        if ev is not None:
            if rows < 10 and ev < 0.35:
                st, det = "info", f"Critic warming up (recent median EV {ev:.2f})."
            elif ev >= 0.35:
                st, det = "good", f"Value head tracks returns well (median EV {ev:.2f}, healthy ≥ 0.35)."
            elif ev >= 0.10:
                st, det = "warn", f"Weak critic signal (median EV {ev:.2f}; target ≥ 0.35)."
            else:
                st, det = "bad", f"Value collapse / uncalibrated critic (median EV {ev:.2f} < 0.10)."
            checks.append({
                "id": "critic",
                "label": "Critic (EV)",
                "status": st,
                "value": f"{ev:.2f}",
                "detail": det,
                "group": "ppo",
                "metric": "explained_var",
            })

        # Entropy
        ent = _recent_median(series.get("entropy", []), 5)
        if ent is not None:
            if ent < 0.20:
                st, det = "bad", f"Entropy collapse ({ent:.2f} < 0.20) — policy nearly deterministic."
            elif ent < 0.45:
                st, det = "warn", f"Low entropy ({ent:.2f} < 0.45) — exploration narrowing."
            else:
                st, det = "good", f"Healthy exploration (recent median entropy {ent:.2f})."
            checks.append({
                "id": "entropy",
                "label": "Entropy",
                "status": st,
                "value": f"{ent:.2f}",
                "detail": det,
                "group": "ppo",
                "metric": "entropy",
            })

        # KL & Clip stability
        kl = _recent_median(series.get("approx_kl", []), 5)
        clip = _recent_median(series.get("clip_frac", []), 5)
        target_kl = _clean_num(cfg.get("target_kl")) or 0.05
        if kl is not None or clip is not None:
            kl_s = f"KL {kl:.4f}" if kl is not None else ""
            clip_s = f"clip {_fmt_pct(clip)}" if clip is not None else ""
            val_str = " · ".join(x for x in (kl_s, clip_s) if x)
            if (kl is not None and kl > target_kl) or (clip is not None and clip > 0.30):
                st = "bad"
                det = f"Updates unstable (KL {kl or 0:.4f} vs target {target_kl:.3f}, clip {_fmt_pct(clip or 0)})."
            elif (kl is not None and kl > target_kl * 0.55) or (clip is not None and clip > 0.20):
                st = "warn"
                det = f"Elevated step size (KL {kl or 0:.4f}, clip {_fmt_pct(clip or 0)}); consider lower LR."
            else:
                st = "good"
                det = f"Updates safely inside PPO trust region (target KL {target_kl:.3f})."
            checks.append({
                "id": "stability",
                "label": "PPO Stability",
                "status": st,
                "value": val_str,
                "detail": det,
                "group": "ppo",
                "metric": "approx_kl",
            })

    # 3. League / Exploiter pressure (when active)
    m_exp = _recent_median(series.get("main_vs_exploiters", []), 5)
    l_hard = _recent_median(series.get("league_hardest_win_rate", []), 5)
    if m_exp is not None or l_hard is not None:
        key_l = "main_vs_exploiters" if m_exp is not None else "league_hardest_win_rate"
        wr = m_exp if m_exp is not None else l_hard
        lbl = "vs Exploiters" if m_exp is not None else "League Hardest"
        assert wr is not None
        if wr < 0.30:
            st, det = "bad", f"Main is being heavily exploited ({lbl} {_fmt_pct(wr)} < 30%)."
        elif wr < 0.42:
            st, det = "warn", f"Vulnerable to tough opponent ({lbl} {_fmt_pct(wr)} < 42%)."
        else:
            st, det = "good", f"Holding up against league ({lbl} {_fmt_pct(wr)})."
        checks.append({
            "id": "league",
            "label": lbl,
            "status": st,
            "value": _fmt_pct(wr),
            "detail": det,
            "group": "league",
            "metric": key_l,
        })

    # 4. Engine & Battle Integrity (panics + decision_limit stalls)
    dec_lim_vals = [float(v) for v in series.get("decision_limit", [])[-10:] if v is not None]
    bat_vals = [float(v) for v in series.get("battles", [])[-10:] if v is not None]
    stall_rate = (sum(dec_lim_vals) / sum(bat_vals)) if (dec_lim_vals and sum(bat_vals) > 0) else 0.0
    if panics > 5:
        st, val_i, det = "bad", f"{panics} panics", f"{panics} engine panics logged — inspect panics.jsonl."
    elif panics > 0:
        st, val_i, det = "warn", f"{panics} panic{'s' if panics != 1 else ''}", f"{panics} engine panic(s) logged."
    elif stall_rate > 0.02:
        st, val_i, det = "warn", f"{_fmt_pct(stall_rate)} stalls", "Over 2% of recent battles hit max_decisions."
    else:
        st, val_i, det = "good", "0 panics", "No engine panics or stalled battles."
    checks.append({
        "id": "integrity",
        "label": "Engine",
        "status": st,
        "value": val_i,
        "detail": det,
        "group": "perf",
        "metric": "mean_turns",
    })

    # Aggregate overall verdict & concise headline
    bad_checks = [c for c in checks if c["status"] == "bad"]
    warn_checks = [c for c in checks if c["status"] == "warn"]
    strength_chk = next((c for c in checks if c["id"] == "strength"), None)

    if bad_checks:
        level = "bad"
        reasons = ", ".join(c["label"] for c in bad_checks[:2])
        headline = f"Needs attention — {reasons}"
    elif warn_checks:
        level = "warn"
        reasons = ", ".join(c["label"] for c in warn_checks[:2])
        headline = f"Watch — {reasons}"
    elif rows < 5 and (strength_chk is None or strength_chk["status"] == "info"):
        level = "warmup"
        headline = "Warming up — collecting initial evaluations"
    else:
        level = "good"
        if strength_chk and "climbing" in strength_chk["detail"].lower():
            headline = f"Looking good — {strength_chk['label']} climbing, diagnostics healthy"
        elif strength_chk and strength_chk["status"] == "good":
            headline = f"Healthy — {strength_chk['label']} near peak, diagnostics clean"
        else:
            headline = "Healthy — optimization clean, awaiting more evals"

    return {
        "kind": run_kind,
        "level": level,
        "headline": headline,
        "primary_metric": primary_key,
        "checks": checks,
        "best": best,
        "trends": trends,
    }


class RunStore:
    """Read-only, mtime-cached index of training runs and Showdown benchmarks."""

    def __init__(self, runs_dir: Path):
        self.runs_dir = runs_dir
        self._lock = threading.Lock()
        self._metrics_cache: dict[Path, tuple[int, int, dict[str, Any]]] = {}

    def _safe_run_dir(self, name: str) -> Path | None:
        if not name or name != Path(name).name or name.startswith("."):
            return None
        try:
            root = self.runs_dir.resolve()
            candidate = (self.runs_dir / name).resolve()
            if not candidate.is_relative_to(root) or candidate == root:
                return None
            return candidate
        except (OSError, ValueError):
            return None

    def _load_metrics(self, run_dir: Path) -> dict[str, Any]:
        metrics_path = run_dir / "metrics.jsonl"
        if not metrics_path.is_file():
            return {"rows": 0, "mtime": 0.0, "series": {}, "latest": {}, "sec_per_update": None}
        try:
            st = metrics_path.stat()
        except OSError:
            return {"rows": 0, "mtime": 0.0, "series": {}, "latest": {}, "sec_per_update": None}
        with self._lock:
            cached = self._metrics_cache.get(metrics_path)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                return cached[2]

        cols: dict[str, list[int | float | None]] = {k: [] for k in SERIES_KEYS}
        cols["cum_battles"] = []
        cols["elapsed_min"] = []
        cols["collect_dps"] = []
        latest: dict[str, int | float | None] = {}
        cum_battles = 0
        total_panics = 0
        rows = 0

        try:
            text = metrics_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {"rows": 0, "mtime": 0.0, "series": {}, "latest": {}, "sec_per_update": None}

        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # ignore partially written trailing line while training appends
            if not isinstance(rec, dict):
                continue
            rows += 1
            for k in SERIES_KEYS:
                v = _clean_num(rec.get(k))
                if k == "update" and v is None:
                    v = _clean_num(rec.get("chunk"))
                cols[k].append(v)
                if v is not None:
                    latest[k] = v
            b = _clean_num(rec.get("battles")) or 0
            cum_battles += int(b)
            cols["cum_battles"].append(cum_battles)
            el = _clean_num(rec.get("elapsed_s"))
            cols["elapsed_min"].append(el / 60.0 if el is not None else None)
            dec = _clean_num(rec.get("decisions"))
            cs = _clean_num(rec.get("collect_s"))
            dps = (dec / cs) if (dec is not None and cs is not None and cs > 0) else None
            cols["collect_dps"].append(dps)
            if dps is not None:
                latest["collect_dps"] = dps
            p = _clean_num(rec.get("panics")) or 0
            total_panics += int(p)

        latest["cum_battles"] = cum_battles
        latest["total_panics"] = total_panics

        # Recent per-update wall speed for ETA estimation (immune to elapsed_s resets on --resume).
        eta_per_update_s = None
        if rows >= 2:
            # Walk back up to 20 rows within the latest monotonically increasing (update, elapsed_s) run.
            end_i = rows - 1
            u_end = cols["update"][end_i]
            e_end = cols["elapsed_s"][end_i]
            if u_end is not None and e_end is not None:
                start_i = end_i
                min_i = max(0, end_i - 20)
                cur_u, cur_e = u_end, e_end
                for idx in range(end_i - 1, min_i - 1, -1):
                    u_i = cols["update"][idx]
                    e_i = cols["elapsed_s"][idx]
                    if u_i is None or e_i is None or u_i >= cur_u or e_i > cur_e:
                        break
                    start_i = idx
                    cur_u, cur_e = u_i, e_i
                if start_i < end_i and u_end > cur_u:
                    eta_per_update_s = max(0.0, (e_end - cur_e) / (u_end - cur_u))
        if eta_per_update_s is None and rows >= 1:
            # Fallback right after a --resume boundary: sum recent per-update step timings.
            recent_wall = []
            for idx in range(max(0, rows - 10), rows):
                parts = [
                    cols[k][idx]
                    for k in ("collect_s", "train_s", "eval_s", "exploiter_s", "tourney_s")
                    if cols[k][idx] is not None
                ]
                if parts:
                    recent_wall.append(float(sum(parts)))
            if recent_wall:
                eta_per_update_s = float(statistics.median(recent_wall))

        parsed = {
            "rows": rows,
            "mtime": st.st_mtime,
            "series": cols,
            "latest": latest,
            "sec_per_update": eta_per_update_s,
        }
        with self._lock:
            self._metrics_cache[metrics_path] = (st.st_mtime_ns, st.st_size, parsed)
        return parsed

    def _run_summary(self, run_dir: Path, now: float) -> dict[str, Any]:
        cfg_file = _read_json(run_dir / "config.json")
        cfg = cfg_file.get("config") if isinstance(cfg_file.get("config"), dict) else {}
        m = self._load_metrics(run_dir)
        latest = m["latest"]
        target_updates = _clean_num(cfg.get("updates"))
        if target_updates is None:
            target_updates = _clean_num(cfg.get("chunks"))
        cur_update = latest.get("update") or 0
        age_s = (now - m["mtime"]) if m["mtime"] > 0 else float("inf")

        if target_updates and cur_update >= target_updates:
            status = "done"
        elif m["rows"] > 0 and age_s <= RUNNING_WINDOW_S:
            status = "running"
        else:
            status = "stopped"

        eta_s = None
        if status == "running" and target_updates and m["sec_per_update"] is not None:
            eta_s = max(0.0, (target_updates - cur_update) * m["sec_per_update"])

        panics_logged = max(int(latest.get("total_panics") or 0), _count_lines(run_dir / "panics.jsonl"))
        health = assess_run_health(cfg, m["series"], latest, m["rows"], panics_logged)
        try:
            dir_mtime = run_dir.stat().st_mtime
        except OSError:
            dir_mtime = 0.0
        return {
            "name": run_dir.name,
            "kind": health["kind"],
            "status": status,
            "started": cfg_file.get("started") or "",
            "host": cfg_file.get("host") or "",
            "torch": cfg_file.get("torch") or "",
            "engine_commit": cfg_file.get("engine_commit") or "",
            "mtime": m["mtime"] or dir_mtime,
            "rows": m["rows"],
            "update": cur_update,
            "target_updates": target_updates,
            "eta_s": eta_s,
            "sec_per_update": m["sec_per_update"],
            "config": cfg,
            "latest": latest,
            "panics": panics_logged,
            "health": health,
        }

    def list_all(self) -> dict[str, Any]:
        now = time.time()
        runs: list[dict[str, Any]] = []
        showdown: list[dict[str, Any]] = []
        tournaments: list[dict[str, Any]] = []
        species_reports: list[dict[str, Any]] = []
        seen_metrics: set[Path] = set()
        if self.runs_dir.is_dir():
            try:
                children = sorted(self.runs_dir.iterdir())
            except OSError:
                children = []
            for child in children:
                try:
                    if not child.is_dir() or child.name.startswith("."):
                        continue
                    has_metrics = (child / "metrics.jsonl").is_file()
                    has_summary = (child / "summary.json").is_file()
                    has_config = (child / "config.json").is_file()
                    if has_metrics:
                        seen_metrics.add(child / "metrics.jsonl")
                    tourney_path = child / "tournament.json"
                    if tourney_path.is_file():
                        tdata = _read_json(tourney_path)
                        standings = tdata.get("standings") if isinstance(tdata.get("standings"), list) else []
                        top = standings[0] if (standings and isinstance(standings[0], dict)) else {}
                        hist = tdata.get("history") if isinstance(tdata.get("history"), list) else []
                        tournaments.append({
                            "name": child.name,
                            "mtime": tourney_path.stat().st_mtime,
                            "teams": tdata.get("teams", ""),
                            "n_participants": len(standings),
                            "top_name": top.get("name", ""),
                            "top_elo": _clean_num(top.get("elo")),
                            "has_history": len(hist) >= 2,
                        })
                    species_path = child / "species.json"
                    if species_path.is_file():
                        sdata = _read_json(species_path)
                        ssum = sdata.get("summary") if isinstance(sdata.get("summary"), dict) else {}
                        sp_list = sdata.get("species") if isinstance(sdata.get("species"), list) else []
                        species_reports.append({
                            "name": child.name,
                            "mtime": species_path.stat().st_mtime,
                            "checkpoint": sdata.get("checkpoint", ""),
                            "opponent": sdata.get("opponent", ""),
                            "teams": sdata.get("teams", ""),
                            "cts": bool(sdata.get("cts", False)),
                            "species_mode": sdata.get("species_mode", ""),
                            "battles": _safe_int(sdata.get("battles"), 0),
                            "species_count": _safe_int(ssum.get("species_count"), len(sp_list)),
                            "corr_impact": _clean_num(ssum.get("corr_impact")),
                        })
                    if has_summary and not has_metrics:
                        cfg = _read_json(child / "config.json")
                        summary = _read_json(child / "summary.json")
                        showdown.append({
                            "name": child.name,
                            "mtime": (child / "summary.json").stat().st_mtime,
                            "config": _sanitize_json(cfg),
                            "summary": _sanitize_json(summary),
                        })
                    elif has_metrics or has_config:
                        summary_obj = self._run_summary(child, now)
                        summary_obj["has_tournament"] = tourney_path.is_file()
                        summary_obj["has_species"] = species_path.is_file()
                        runs.append(summary_obj)
                except OSError:
                    continue

        with self._lock:
            stale = [p for p in self._metrics_cache if p not in seen_metrics]
            for p in stale:
                self._metrics_cache.pop(p, None)

        # Running first, then newest mtime first.
        runs.sort(key=lambda r: (0 if r["status"] == "running" else 1, -r["mtime"]))
        showdown.sort(key=lambda s: -s["mtime"])
        tournaments.sort(key=lambda t: -t["mtime"])
        species_reports.sort(key=lambda s: -s["mtime"])
        return {
            "runs": runs,
            "showdown": showdown,
            "tournaments": tournaments,
            "species_reports": species_reports,
            "server_time": now,
            "runs_dir": str(self.runs_dir),
        }

    def get_run(self, name: str) -> dict[str, Any] | None:
        run_dir = self._safe_run_dir(name)
        if run_dir is None or not run_dir.is_dir():
            return None
        now = time.time()
        summary = self._run_summary(run_dir, now)
        m = self._load_metrics(run_dir)
        summary["series"] = m["series"]
        summary["tail_log"] = _tail_lines(run_dir / "train.log", 40)
        tourney_path = run_dir / "tournament.json"
        summary["tournament"] = _read_json(tourney_path) if tourney_path.is_file() else None
        return summary

    def get_tournament(self, name: str) -> dict[str, Any] | None:
        run_dir = self._safe_run_dir(name)
        if run_dir is None:
            return None
        path = run_dir / "tournament.json"
        if not path.is_file():
            return None
        data = _read_json(path)
        return data if data else None

    def get_species_report(self, name: str) -> dict[str, Any] | None:
        run_dir = self._safe_run_dir(name)
        if run_dir is None:
            return None
        path = run_dir / "species.json"
        if not path.is_file():
            return None
        data = _read_json(path)
        return data if data else None


_SYSTEM_CACHE_TTL_S = 3.0
_system_cache_lock = threading.Lock()
_system_cache_ts: float = 0.0
_system_cache_val: dict[str, Any] | None = None


def _parse_optional_float(raw: str) -> float | None:
    try:
        v = float(raw.strip())
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _parse_optional_int(raw: str) -> int | None:
    v = _parse_optional_float(raw)
    return int(v) if v is not None else None


def query_system(*, force: bool = False) -> dict[str, Any]:
    """Optional GPU telemetry via `nvidia-smi` (returns `gpu: None` if unavailable; 3s TTL cached)."""
    global _system_cache_ts, _system_cache_val
    now_mono = time.monotonic()
    with _system_cache_lock:
        if not force and _system_cache_val is not None and (now_mono - _system_cache_ts) < _SYSTEM_CACHE_TTL_S:
            return dict(_system_cache_val)

    gpu = None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2.0, check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                gpu = {
                    "name": parts[0],
                    "util_pct": _parse_optional_float(parts[1]),
                    "mem_used_mib": _parse_optional_int(parts[2]),
                    "mem_total_mib": _parse_optional_int(parts[3]),
                    "temp_c": _parse_optional_int(parts[4]),
                    "processes": [],
                }
        if gpu is not None:
            procs = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2.0, check=False,
            )
            if procs.returncode == 0:
                for line in procs.stdout.strip().splitlines():
                    bits = [b.strip() for b in line.split(",")]
                    if len(bits) >= 3:
                        gpu["processes"].append({
                            "pid": bits[0],
                            "name": Path(bits[1]).name,
                            "mem_mib": _parse_optional_int(bits[2]) or 0,
                        })
    except (OSError, subprocess.TimeoutExpired, ValueError):
        gpu = None
    result = {"gpu": gpu, "server_time": time.time()}
    with _system_cache_lock:
        _system_cache_ts = time.monotonic()
        _system_cache_val = result
    return dict(result)


def list_discord_docs(docs_dir: Path = DOCS_DIR) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for doc_id, title, filename, subtitle in DISCORD_DOCS:
        p = docs_dir / filename
        try:
            st = p.stat()
            exists, mtime, size = True, st.st_mtime, st.st_size
        except OSError:
            exists, mtime, size = False, None, 0
        items.append({
            "id": doc_id,
            "title": title,
            "subtitle": subtitle,
            "filename": filename,
            "exists": exists,
            "mtime": mtime,
            "size": size,
        })
    return items


def read_discord_doc(docs_dir: Path, doc_id: str) -> dict[str, Any] | None:
    meta = DISCORD_DOC_MAP.get(doc_id)
    if meta is None:
        return None
    title, filename, subtitle = meta
    p = docs_dir / filename
    try:
        st = p.stat()
        markdown = p.read_text(encoding="utf-8")
    except OSError:
        return None
    return {
        "id": doc_id,
        "title": title,
        "subtitle": subtitle,
        "filename": filename,
        "mtime": st.st_mtime,
        "size": st.st_size,
        "markdown": markdown,
    }


def make_handler(store: RunStore, html_bytes: bytes, docs_dir: Path = DOCS_DIR):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # quiet stdout
            return

        def _send(self, code: int, body: bytes, content_type: str, cache: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, code: int = HTTPStatus.OK) -> None:
            payload = json.dumps(_sanitize_json(obj), allow_nan=False).encode("utf-8")
            self._send(code, payload, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, html_bytes, "text/html; charset=utf-8")
            elif path == "/api/runs":
                self._send_json(store.list_all())
            elif path.startswith("/api/run/"):
                name = unquote(path.removeprefix("/api/run/"))
                data = store.get_run(name)
                if data is None:
                    self._send_json({"error": f"run {name!r} not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(data)
            elif path.startswith("/api/tournament/"):
                name = unquote(path.removeprefix("/api/tournament/"))
                data = store.get_tournament(name)
                if data is None:
                    self._send_json({"error": f"tournament {name!r} not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(data)
            elif path.startswith("/api/species/"):
                name = unquote(path.removeprefix("/api/species/"))
                data = store.get_species_report(name)
                if data is None:
                    self._send_json({"error": f"species report {name!r} not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(data)
            elif path == "/api/docs":
                self._send_json({"docs": list_discord_docs(docs_dir)})
            elif path.startswith("/api/doc/"):
                doc_id = unquote(path.removeprefix("/api/doc/"))
                data = read_discord_doc(docs_dir, doc_id)
                if data is None:
                    self._send_json({"error": f"doc {doc_id!r} not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(data)
            elif path == "/api/system":
                self._send_json(query_system())
            elif path == "/health":
                self._send_json({"ok": True})
            else:
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def create_server(
    runs_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8019,
    docs_dir: Path | None = None,
) -> ReusableThreadingHTTPServer:
    store = RunStore(runs_dir)
    html = HTML_PATH.read_bytes()
    resolved_docs = DOCS_DIR if docs_dir is None else docs_dir
    return ReusableThreadingHTTPServer((host, port), make_handler(store, html, resolved_docs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1", help="bind address (use 0.0.0.0 for LAN access)")
    ap.add_argument("--port", type=int, default=8019)
    ap.add_argument("--runs", type=Path, default=PROJECT_DIR / "runs", help="runs directory to watch")
    args = ap.parse_args()
    server = create_server(args.runs, args.host, args.port)
    print(f"Augur dashboard reading {args.runs} -> http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
