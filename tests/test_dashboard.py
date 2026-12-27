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
        exc.value.close()
        with pytest.raises(urllib.error.HTTPError) as exc:
            opener.open(f"{base}/api/tournament/missing")
        assert exc.value.code == 404
        exc.value.close()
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


def test_health_assessment_detects_healthy_warn_bad_and_warmup(tmp_path):
    # 1. Healthy climbing PPO run
    healthy_rows = [
        {"update": u, "decisions": 10000, "total_decisions": u * 10000, "battles": 300,
         "collect_s": 1.0, "train_s": 0.5, "elapsed_s": float(u * 2),
         "explained_var": 0.52, "entropy": 1.25, "approx_kl": 0.005, "clip_frac": 0.05,
         "panics": 0, **({"vs_heuristic": 0.45 + 0.03 * (u // 5)} if u % 5 == 0 else {})}
        for u in range(1, 21)
    ]
    _write_run(tmp_path, "ppo-healthy", updates=100, rows=healthy_rows)

    # 2. Unhealthy PPO run: entropy collapse, value collapse, regression from peak, panics
    bad_rows = [
        {"update": u, "decisions": 10000, "total_decisions": u * 10000, "battles": 300,
         "collect_s": 1.0, "train_s": 0.5, "elapsed_s": float(u * 2),
         "explained_var": 0.02, "entropy": 0.12, "approx_kl": 0.08, "clip_frac": 0.38,
         "panics": 2 if u <= 4 else 0,
         **({"vs_heuristic": {5: 0.72, 10: 0.68, 15: 0.58, 20: 0.52}[u]} if u in (5, 10, 15, 20) else {})}
        for u in range(1, 21)
    ]
    _write_run(tmp_path, "ppo-broken", updates=100, rows=bad_rows)

    # 3. Warmup run (few updates, no evals yet)
    _write_run(
        tmp_path, "ppo-warmup", updates=100,
        rows=[{"update": 1, "decisions": 1000, "total_decisions": 1000, "battles": 40,
               "collect_s": 1.0, "elapsed_s": 1.0, "explained_var": 0.15, "entropy": 1.8,
               "approx_kl": 0.004, "clip_frac": 0.03}],
    )

    store = RunStore(tmp_path)
    by_name = {r["name"]: r for r in store.list_all()["runs"]}

    h_good = by_name["ppo-healthy"]["health"]
    assert h_good["level"] == "good"
    assert h_good["primary_metric"] == "vs_heuristic"
    assert h_good["best"]["vs_heuristic"]["val"] == pytest.approx(0.57)
    assert h_good["trends"]["vs_heuristic"] > 0

    h_bad = by_name["ppo-broken"]["health"]
    assert h_bad["level"] == "bad"
    bad_ids = {c["id"] for c in h_bad["checks"] if c["status"] == "bad"}
    assert {"strength", "critic", "entropy", "stability", "integrity"}.issubset(bad_ids)

    h_warm = by_name["ppo-warmup"]["health"]
    assert h_warm["level"] == "warmup"


def test_dashboard_supports_distill_and_specialist_runs(tmp_path):
    # Distill run uses `chunk` / `chunks` and `vs_teacher`, `top1_agree`, `kl`
    d_dir = tmp_path / "distill-cts"
    d_dir.mkdir(parents=True)
    (d_dir / "config.json").write_text(json.dumps({
        "config": {"run": "distill-cts", "chunks": 10, "teams": "vgc_mix"},
        "engine_commit": "abcdef1234567",
    }))
    d_rows = [
        {"chunk": ch, "decisions": 50000, "total_decisions": ch * 50000,
         "collect_s": 2.0, "train_s": 1.0, "elapsed_s": float(ch * 3),
         "kl": 0.5 - 0.03 * ch, "val_mse": 0.1, "top1_agree": 0.55 + 0.02 * ch,
         **({"vs_teacher": 0.42 + 0.02 * ch, "vs_heur": 0.65 + 0.01 * ch} if ch % 2 == 0 else {})}
        for ch in range(1, 11)
    ]
    (d_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in d_rows) + "\n")

    # Specialist run uses `archetype` and `vs_base`
    s_dir = tmp_path / "spec-perish"
    s_dir.mkdir(parents=True)
    (s_dir / "config.json").write_text(json.dumps({
        "config": {"run": "spec-perish", "updates": 20, "archetype": "perish"},
        "engine_commit": "abcdef1234567",
    }))
    s_rows = [
        {"update": u, "decisions": 8000, "total_decisions": u * 8000, "battles": 200,
         "collect_s": 1.0, "train_s": 0.4, "elapsed_s": float(u * 2),
         "explained_var": 0.48, "entropy": 1.1, "approx_kl": 0.006, "clip_frac": 0.05,
         "shaping_scale": max(0.0, 1.0 - u / 10.0), "perish_kos": 12,
         **({"vs_base": 0.50 + 0.03 * (u // 5), "vs_base_ci95": 0.04} if u % 5 == 0 else {})}
        for u in range(1, 16)
    ]
    (s_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in s_rows) + "\n")

    store = RunStore(tmp_path)
    by_name = {r["name"]: r for r in store.list_all()["runs"]}

    dist = by_name["distill-cts"]
    assert dist["kind"] == "distill"
    assert dist["status"] == "done"
    assert dist["update"] == 10 and dist["target_updates"] == 10
    assert dist["health"]["level"] == "good"
    assert dist["health"]["primary_metric"] == "vs_teacher"

    spec = by_name["spec-perish"]
    assert spec["kind"] == "specialist"
    assert spec["health"]["level"] == "good"
    assert spec["health"]["primary_metric"] == "vs_base"
    assert spec["latest"]["vs_base"] == pytest.approx(0.59)


def test_dashboard_serves_discord_docs(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "DISCORD_BACKLOG.md").write_text("# Backlog\n\n## Tier 1\n- Idea A\n", encoding="utf-8")
    (docs_dir / "DISCORD_IDEAS.md").write_text("# Original Ideas\n\n| # | Idea |\n|---|---|\n| 1 | Foo |\n", encoding="utf-8")
    (docs_dir / "SECRET.md").write_text("do not serve", encoding="utf-8")

    server = create_server(runs_dir, host="127.0.0.1", port=0, docs_dir=docs_dir)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{base}/") as r:
            html = r.read().decode("utf-8")
        assert 'data-tab="ideas"' in html
        assert "Discord Ideas" in html

        with opener.open(f"{base}/api/docs") as r:
            docs_list = json.loads(r.read())
        ids = [d["id"] for d in docs_list["docs"]]
        assert ids == ["backlog", "ideas"]
        assert all(d["exists"] for d in docs_list["docs"])

        with opener.open(f"{base}/api/doc/backlog") as r:
            backlog = json.loads(r.read())
        assert backlog["filename"] == "DISCORD_BACKLOG.md"
        assert "# Backlog" in backlog["markdown"]

        with opener.open(f"{base}/api/doc/ideas") as r:
            ideas = json.loads(r.read())
        assert ideas["filename"] == "DISCORD_IDEAS.md"
        assert "| 1 | Foo |" in ideas["markdown"]

        for bad in ("secret", "..%2FSECRET.md", "unknown"):
            with pytest.raises(urllib.error.HTTPError) as exc:
                opener.open(f"{base}/api/doc/{bad}")
            assert exc.value.code == 404
            exc.value.close()
    finally:
        server.shutdown()
        server.server_close()



def test_dashboard_default_docs_dir_finds_repo_discord_docs(tmp_path):
    server = create_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{base}/api/docs") as r:
            docs = json.loads(r.read())["docs"]
        assert [d["id"] for d in docs] == ["backlog", "ideas"]
        assert all(d["exists"] and d["size"] > 1000 for d in docs)
        for doc_id in ("backlog", "ideas"):
            with opener.open(f"{base}/api/doc/{doc_id}") as r:
                payload = json.loads(r.read())
            assert len(payload["markdown"]) > 1000
    finally:
        server.shutdown()
        server.server_close()



def test_dashboard_serves_species_report(tmp_path):
    sp_dir = tmp_path / "species-xformer-self-meta"
    sp_dir.mkdir(parents=True)
    report = {
        "version": 1,
        "generated_at": "2026-12-18 10:50:00",
        "checkpoint": "runs/xformer-md-cts-007/latest.pt",
        "opponent": "self",
        "teams": "meta",
        "cts": True,
        "species_mode": "movepool",
        "battles": 500,
        "summary": {
            "samples": 1000,
            "species_count": 2,
            "overall_wr": 0.5,
            "overall_pred_wr": 0.502,
            "corr_pred_actual": 0.78,
            "corr_impact": 0.81,
        },
        "species": [
            {
                "species_id": 1, "id": "incineroar", "name": "Incineroar", "types": ["Fire", "Dark"],
                "bst": 530, "games": 200, "usage_pct": 20.0, "non_mirror_games": 160,
                "wins": 92, "losses": 68, "ties": 0, "win_rate": 0.575, "ci95": 0.076,
                "model_pred_wr": 0.56, "t1_pred_wr": 0.565, "model_impact_pp": 3.4,
                "actual_impact_pp": 4.1, "val_gap_pp": -1.5, "impact_gap_pp": -0.7,
                "bring_rate": 0.82, "lead_rate": 0.45, "brought_games": 130,
                "brought_wr": 0.59, "benched_wr": 0.50, "lead_games": 72, "lead_wr": 0.61,
                "vs_games": 160, "vs_win_rate": 0.425, "model_vs_pred_wr": 0.44,
            },
        ],
    }
    (sp_dir / "species.json").write_text(json.dumps(report), encoding="utf-8")

    server = create_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{base}/") as r:
            html = r.read().decode("utf-8")
        assert 'data-tab="species"' in html
        assert "Species Meta" in html

        with opener.open(f"{base}/api/runs") as r:
            listing = json.loads(r.read())
        assert [s["name"] for s in listing["species_reports"]] == ["species-xformer-self-meta"]
        assert listing["species_reports"][0]["species_mode"] == "movepool"

        with opener.open(f"{base}/api/species/species-xformer-self-meta") as r:
            loaded = json.loads(r.read())
        assert loaded["species"][0]["name"] == "Incineroar"
        assert loaded["summary"]["corr_impact"] == pytest.approx(0.81)

        with pytest.raises(urllib.error.HTTPError) as exc:
            opener.open(f"{base}/api/species/..%2Fescape")
        assert exc.value.code == 404
        exc.value.close()
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_style_keys_match_move_style_without_numpy_import():
    from ppokemon_rl import dashboard, move_style

    assert dashboard.STYLE_SERIES_KEYS == move_style.STYLE_SERIES_KEYS


def test_dashboard_sanitizes_nan_in_config_tournament_species_and_showdown(tmp_path):
    run_dir = tmp_path / "nan-run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text('{"config": {"updates": 10, "lr": NaN, "nested": [Infinity, 1.0]}}')
    (run_dir / "metrics.jsonl").write_text('{"update": 1, "decisions": 100, "elapsed_s": 1.0}\n')
    (run_dir / "tournament.json").write_text(
        '{"teams": "meta", "standings": [{"name": "a", "elo": NaN, "ci95": Infinity}], "matrix": [[NaN]]}'
    )
    (run_dir / "species.json").write_text(
        '{"battles": "bad_int", "summary": {"corr_impact": NaN}, "species": [{"name": "Pikachu", "win_rate": NaN}]}'
    )
    sd_dir = tmp_path / "showdown-nan"
    sd_dir.mkdir()
    (sd_dir / "config.json").write_text('{"checkpoint": "a.pt", "bad": NaN}')
    (sd_dir / "summary.json").write_text('{"win_rate": NaN, "ci95": NaN, "nested": {"x": Infinity}}')

    server = create_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{base}/api/runs") as r:
            listing = json.loads(r.read())
        assert listing["runs"][0]["config"]["lr"] is None
        assert listing["runs"][0]["config"]["nested"] == [None, 1.0]
        assert listing["showdown"][0]["summary"]["win_rate"] is None
        assert listing["showdown"][0]["summary"]["nested"]["x"] is None
        assert listing["species_reports"][0]["battles"] == 0
        with opener.open(f"{base}/api/tournament/nan-run") as r:
            td = json.loads(r.read())
        assert td["standings"][0]["elo"] is None
        assert td["matrix"] == [[None]]
        with opener.open(f"{base}/api/species/nan-run") as r:
            sp = json.loads(r.read())
        assert sp["species"][0]["win_rate"] is None
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_resumed_run_eta_and_cache_eviction(tmp_path):
    # Simulate a --resume appending metrics where elapsed_s resets to 0.0
    rows = [
        {"update": 1, "decisions": 1000, "collect_s": 2.0, "train_s": 3.0, "elapsed_s": 5.0},
        {"update": 2, "decisions": 1000, "collect_s": 2.0, "train_s": 3.0, "elapsed_s": 10.0},
        {"update": 3, "decisions": 1000, "collect_s": 2.0, "train_s": 3.0, "elapsed_s": 15.0},
        # Resumed at update 4: elapsed_s restarted at 5.0 (< 15.0)
        {"update": 4, "decisions": 1000, "collect_s": 2.0, "train_s": 3.0, "elapsed_s": 5.0},
    ]
    _write_run(tmp_path, "resumed-run", updates=100, rows=rows)
    store = RunStore(tmp_path)
    summary = store.list_all()["runs"][0]
    assert summary["sec_per_update"] == pytest.approx(5.0)
    assert summary["eta_s"] == pytest.approx(96 * 5.0)
    assert len(store._metrics_cache) == 1

    # Add a second resumed update (elapsed_s now increases 5.0 -> 11.0 => 6.0 s/u)
    with (tmp_path / "resumed-run" / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"update": 5, "decisions": 1000, "collect_s": 2.5, "train_s": 3.5, "elapsed_s": 11.0}) + "\n")
    summary2 = store.list_all()["runs"][0]
    assert summary2["sec_per_update"] == pytest.approx(6.0)
    assert summary2["eta_s"] == pytest.approx(95 * 6.0)

    # Deleting the run evicts its stale cache entry on next list_all()
    import shutil
    shutil.rmtree(tmp_path / "resumed-run")
    assert store.list_all()["runs"] == []
    assert len(store._metrics_cache) == 0


def test_dashboard_query_system_ttl_cache_and_na_fields(monkeypatch):
    from types import SimpleNamespace

    from ppokemon_rl import dashboard

    calls = 0

    def fake_run(cmd, **_kwargs):
        nonlocal calls
        calls += 1
        if "--query-gpu=" in " ".join(cmd):
            return SimpleNamespace(returncode=0, stdout="NVIDIA RTX 4060 Ti, 42, [N/A], 16384, [N/A]\n")
        return SimpleNamespace(returncode=0, stdout="1234, /usr/bin/python3, [N/A]\n")

    monkeypatch.setattr(dashboard.subprocess, "run", fake_run)
    r1 = dashboard.query_system(force=True)
    assert r1["gpu"]["name"] == "NVIDIA RTX 4060 Ti"
    assert r1["gpu"]["util_pct"] == 42.0
    assert r1["gpu"]["mem_used_mib"] is None
    assert r1["gpu"]["mem_total_mib"] == 16384
    assert r1["gpu"]["temp_c"] is None
    assert r1["gpu"]["processes"] == [{"pid": "1234", "name": "python3", "mem_mib": 0}]
    assert calls == 2

    # Second call within TTL uses cache (no additional subprocess calls)
    r2 = dashboard.query_system()
    assert r2["gpu"]["name"] == "NVIDIA RTX 4060 Ti"
    assert calls == 2

