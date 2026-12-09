"""Lightweight read-only training dashboard for `ppokemon-rl`.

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
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

PROJECT_DIR = Path(__file__).resolve().parents[2]
HTML_PATH = Path(__file__).with_name("dashboard.html")
RUNNING_WINDOW_S = 180.0  # consider a run active if metrics.jsonl updated within 3 minutes

SERIES_KEYS = (
    "update",
    "total_decisions",
    "elapsed_s",
    "lr",
    "decisions",
    "battles",
    "mean_turns",
    "collect_s",
    "train_s",
    "eval_s",
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "magnet_kl",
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
    "league_hardest_win_rate",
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
)


def _clean_num(val: Any) -> int | float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    return None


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


class RunStore:
    """Read-only, mtime-cached index of training runs and Showdown benchmarks."""

    def __init__(self, runs_dir: Path):
        self.runs_dir = runs_dir
        self._metrics_cache: dict[Path, tuple[int, int, dict[str, Any]]] = {}

    def _load_metrics(self, run_dir: Path) -> dict[str, Any]:
        metrics_path = run_dir / "metrics.jsonl"
        if not metrics_path.is_file():
            return {"rows": 0, "mtime": 0.0, "series": {}, "latest": {}}
        try:
            st = metrics_path.stat()
        except OSError:
            return {"rows": 0, "mtime": 0.0, "series": {}, "latest": {}}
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
            return {"rows": 0, "mtime": 0.0, "series": {}, "latest": {}}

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

        # Recent decisions/s and per-update wall speed for ETA estimation.
        eta_per_update_s = None
        if rows >= 2:
            span = min(rows - 1, 20)
            u0, u1 = cols["update"][-1 - span], cols["update"][-1]
            e0, e1 = cols["elapsed_s"][-1 - span], cols["elapsed_s"][-1]
            if u0 is not None and u1 is not None and e0 is not None and e1 is not None and u1 > u0:
                eta_per_update_s = max(0.0, (e1 - e0) / (u1 - u0))

        parsed = {
            "rows": rows,
            "mtime": st.st_mtime,
            "series": cols,
            "latest": latest,
            "sec_per_update": eta_per_update_s,
        }
        self._metrics_cache[metrics_path] = (st.st_mtime_ns, st.st_size, parsed)
        return parsed

    def _run_summary(self, run_dir: Path, now: float) -> dict[str, Any]:
        cfg_file = _read_json(run_dir / "config.json")
        cfg = cfg_file.get("config") if isinstance(cfg_file.get("config"), dict) else {}
        m = self._load_metrics(run_dir)
        latest = m["latest"]
        target_updates = _clean_num(cfg.get("updates"))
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
        return {
            "name": run_dir.name,
            "status": status,
            "started": cfg_file.get("started") or "",
            "host": cfg_file.get("host") or "",
            "torch": cfg_file.get("torch") or "",
            "engine_commit": cfg_file.get("engine_commit") or "",
            "mtime": m["mtime"] or run_dir.stat().st_mtime,
            "rows": m["rows"],
            "update": cur_update,
            "target_updates": target_updates,
            "eta_s": eta_s,
            "sec_per_update": m["sec_per_update"],
            "config": cfg,
            "latest": latest,
            "panics": panics_logged,
        }

    def list_all(self) -> dict[str, Any]:
        now = time.time()
        runs: list[dict[str, Any]] = []
        showdown: list[dict[str, Any]] = []
        tournaments: list[dict[str, Any]] = []
        if self.runs_dir.is_dir():
            for child in sorted(self.runs_dir.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                has_metrics = (child / "metrics.jsonl").is_file()
                has_summary = (child / "summary.json").is_file()
                has_config = (child / "config.json").is_file()
                tourney_path = child / "tournament.json"
                if tourney_path.is_file():
                    tdata = _read_json(tourney_path)
                    standings = tdata.get("standings") if isinstance(tdata.get("standings"), list) else []
                    top = standings[0] if standings else {}
                    tournaments.append({
                        "name": child.name,
                        "mtime": tourney_path.stat().st_mtime,
                        "teams": tdata.get("teams", ""),
                        "n_participants": len(standings),
                        "top_name": top.get("name", ""),
                        "top_elo": _clean_num(top.get("elo")),
                        "has_history": len(tdata.get("history") or []) >= 2,
                    })
                if has_summary and not has_metrics:
                    cfg = _read_json(child / "config.json")
                    summary = _read_json(child / "summary.json")
                    showdown.append({
                        "name": child.name,
                        "mtime": (child / "summary.json").stat().st_mtime,
                        "config": cfg,
                        "summary": {k: (_clean_num(v) if isinstance(v, (int, float)) else v)
                                    for k, v in summary.items()},
                    })
                elif has_metrics or has_config:
                    summary_obj = self._run_summary(child, now)
                    summary_obj["has_tournament"] = tourney_path.is_file()
                    runs.append(summary_obj)

        # Running first, then newest mtime first.
        runs.sort(key=lambda r: (0 if r["status"] == "running" else 1, -r["mtime"]))
        showdown.sort(key=lambda s: -s["mtime"])
        tournaments.sort(key=lambda t: -t["mtime"])
        return {
            "runs": runs,
            "showdown": showdown,
            "tournaments": tournaments,
            "server_time": now,
            "runs_dir": str(self.runs_dir),
        }

    def get_run(self, name: str) -> dict[str, Any] | None:
        if not name or name != Path(name).name or name.startswith("."):
            return None
        run_dir = self.runs_dir / name
        if not run_dir.is_dir():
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
        if not name or name != Path(name).name or name.startswith("."):
            return None
        path = self.runs_dir / name / "tournament.json"
        if not path.is_file():
            return None
        data = _read_json(path)
        return data if data else None


def query_system() -> dict[str, Any]:
    """Optional GPU telemetry via `nvidia-smi` (returns `gpu: None` if unavailable)."""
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
                    "util_pct": _clean_num(float(parts[1])) if parts[1].replace(".", "", 1).isdigit() else None,
                    "mem_used_mib": int(float(parts[2])),
                    "mem_total_mib": int(float(parts[3])),
                    "temp_c": int(float(parts[4])) if parts[4].replace(".", "", 1).isdigit() else None,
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
                            "mem_mib": int(float(bits[2])) if bits[2].replace(".", "", 1).isdigit() else 0,
                        })
    except (OSError, subprocess.TimeoutExpired, ValueError):
        gpu = None
    return {"gpu": gpu, "server_time": time.time()}


def make_handler(store: RunStore, html_bytes: bytes):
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
            payload = json.dumps(obj, allow_nan=False).encode("utf-8")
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
            elif path == "/api/system":
                self._send_json(query_system())
            elif path == "/health":
                self._send_json({"ok": True})
            else:
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def create_server(runs_dir: Path, host: str = "127.0.0.1", port: int = 8019) -> ReusableThreadingHTTPServer:
    store = RunStore(runs_dir)
    html = HTML_PATH.read_bytes()
    return ReusableThreadingHTTPServer((host, port), make_handler(store, html))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1", help="bind address (use 0.0.0.0 for LAN access)")
    ap.add_argument("--port", type=int, default=8019)
    ap.add_argument("--runs", type=Path, default=PROJECT_DIR / "runs", help="runs directory to watch")
    args = ap.parse_args()
    server = create_server(args.runs, args.host, args.port)
    print(f"ppokemon-rl dashboard reading {args.runs} -> http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
