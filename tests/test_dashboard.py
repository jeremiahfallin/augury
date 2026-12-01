"""Tests for the read-only training dashboard (`dashboard.py`)."""

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from ppokemon_rl.dashboard import RunStore, create_server


def _write_run(base: Path, name: str, updates: int, rows: list[dict], extra_raw_line: str = "") -> None:
    d = base / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({
        "config": {"run": name, "updates": updates, "teams": "meta", "mutate_frac": 0.5, "pair_dim": 32},
        "engine_commit": "f5105f5214433b1365d1b3948bb52a7076610b44",
        "host": "tower-rl",
        "started": "2026-11-29 23:27:00",
    }))
    lines = [json.dumps(r) for r in rows]
    if extra_raw_line:
        lines.append(extra_raw_line)
    (d / "metrics.jsonl").write_text("\n".join(lines) + "\n")
    (d / "train.log").write_text("line 1\nline 2\nline 3\n")


def _write_showdown(base: Path, name: str) -> None:
    d = base / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({
        "checkpoint": "runs/aux-001/latest.pt",
        "opponent": "heuristic",
        "engine_commit": "ec91eb0",
    }))
    (d / "summary.json").write_text(json.dumps({
        "battles": 500, "counted": 500, "wins": 232, "losses": 268, "ties": 0,
        "desyncs": 0, "win_rate": 0.464, "ci95": 0.0437, "seconds": 66.1,
    }))


def test_store_parses_runs_showdown_nan_and_partial_lines(tmp_path):
    _write_run(
        tmp_path,
        "meta-live",
        updates=100,
        rows=[
            {"update": 1, "decisions": 30000, "total_decisions": 30000, "battles": 1000,
             "collect_s": 2.0, "train_s": 2.0, "elapsed_s": 4.0, "explained_var": float("nan")},
            {"update": 2, "decisions": 30000, "total_decisions": 60000, "battles": 1100,
             "collect_s": 1.5, "train_s": 2.0, "elapsed_s": 7.5, "vs_heuristic": 0.35,
             "vs_anchor": 0.52, "vs_heuristic_random": 0.41, "panics": 0},
        ],
        extra_raw_line='{"update": 3, "truncated": ',  # simulate mid-write trailing line
    )
    _write_run(
        tmp_path,
        "done-run",
        updates=2,
        rows=[
            {"update": 1, "decisions": 15000, "total_decisions": 15000, "battles": 500,
             "collect_s": 2.0, "elapsed_s": 3.0},
            {"update": 2, "decisions": 15000, "total_decisions": 30000, "battles": 500,
             "collect_s": 2.0, "elapsed_s": 6.0, "vs_random": 0.92},
        ],
    )
    _write_showdown(tmp_path, "showdown-aux-001-heuristic")

    store = RunStore(tmp_path)
    listing = store.list_all()
    assert len(listing["runs"]) == 2
    assert len(listing["showdown"]) == 1
    # Running run is sorted ahead of completed run.
    assert listing["runs"][0]["name"] == "meta-live"
    assert listing["runs"][0]["status"] == "running"
    assert listing["runs"][0]["eta_s"] == pytest.approx(98 * 3.5)
    assert listing["runs"][1]["name"] == "done-run"
    assert listing["runs"][1]["status"] == "done"

    detail = store.get_run("meta-live")
    assert detail is not None
    assert detail["rows"] == 2
    assert detail["series"]["cum_battles"] == [1000, 2100]
    assert detail["series"]["explained_var"] == [None, None]  # NaN sanitized to None
    assert detail["series"]["collect_dps"] == [15000.0, 20000.0]
    assert detail["series"]["vs_anchor"] == [None, 0.52]
    assert detail["series"]["vs_heuristic_random"] == [None, 0.41]
    assert detail["latest"]["vs_anchor"] == 0.52
    assert detail["latest"]["vs_heuristic_random"] == 0.41
    assert detail["tail_log"] == ["line 1", "line 2", "line 3"]
    # Path traversal rejected
    assert store.get_run("../escape") is None
    assert store.get_run("nonexistent") is None


def test_http_endpoints_serve_strict_json_and_html(tmp_path):
    _write_run(
        tmp_path,
        "test-run",
        updates=10,
        rows=[{"update": 1, "decisions": 1000, "total_decisions": 1000, "battles": 40,
               "collect_s": 0.5, "elapsed_s": 1.0, "vs_random": 0.8}],
    )
    server = create_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{base}/") as r:
            body = r.read().decode("utf-8")
            assert r.status == 200 and "ppokemon-rl" in body
        with opener.open(f"{base}/api/runs") as r:
            data = json.loads(r.read())
            assert [x["name"] for x in data["runs"]] == ["test-run"]
        with opener.open(f"{base}/api/run/test-run") as r:
            detail = json.loads(r.read())
            assert detail["latest"]["vs_random"] == 0.8
        with opener.open(f"{base}/health") as r:
            assert json.loads(r.read()) == {"ok": True}
        with pytest.raises(urllib.error.HTTPError) as exc:
            opener.open(f"{base}/api/run/missing")
        assert exc.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as exc:
            opener.open(f"{base}/api/tournament/missing")
        assert exc.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_serves_tournament_json(tmp_path):
    _write_run(
        tmp_path,
        "xformer-exp",
        updates=50,
        rows=[{"update": 10, "decisions": 5000, "total_decisions": 5000, "battles": 100,
               "collect_s": 1.0, "elapsed_s": 2.0, "elo": 1420.5, "elo_ci95": 32.1,
               "exploiter_level": 0.75, "exploiter_live_wr": 0.52, "exploiter_archived": 1}],
    )
    (tmp_path / "xformer-exp" / "tournament.json").write_text(json.dumps({
        "teams": "meta",
        "anchor": "random",
        "anchor_elo": 1000.0,
        "standings": [
            {"name": "update_0010", "kind": "milestone", "arch": "transformer", "elo": 1420.5, "ci95": 32.1, "games": 200, "win_rate": 0.78},
            {"name": "random", "kind": "builtin", "arch": "builtin", "elo": 1000.0, "ci95": 0.0, "games": 200, "win_rate": 0.22},
        ],
        "order": ["update_0010", "random"],
        "matrix": [[None, 0.78], [0.22, None]],
        "games_matrix": [[0, 200], [200, 0]],
        "history": [{"update": 10, "elapsed_s": 2.0, "ratings": {"update_0010": 1420.5, "random": 1000.0}}],
    }))
    store = RunStore(tmp_path)
    listing = store.list_all()
    assert len(listing["tournaments"]) == 1
    assert listing["tournaments"][0]["top_elo"] == 1420.5
    assert listing["runs"][0]["has_tournament"] is True
    detail = store.get_run("xformer-exp")
    assert detail["latest"]["elo"] == 1420.5
    assert detail["latest"]["exploiter_level"] == 0.75
    assert detail["tournament"]["standings"][0]["name"] == "update_0010"
    assert store.get_tournament("xformer-exp")["teams"] == "meta"
    assert store.get_tournament("../escape") is None
