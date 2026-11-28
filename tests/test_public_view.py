"""F10: người chưa đăng nhập (và trang tĩnh) chỉ thấy số liệu gộp ô lưới / 15 phút, k ≥ 5.

Không mã sự kiện, mốc giây, frame, toạ độ ảnh, mã track, bảng hành vi theo xe.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from saferoad.config import Config
from saferoad.dashboard.access import AccessControl, add_user
from saferoad.privacy.public_view import public_summary, public_view

ROOT = Path(__file__).resolve().parents[1]
#: Trường cho phép lần ra một phương tiện/thời điểm cụ thể.
FORBIDDEN_KEYS = {"event_id", "frame_idx", "track_a", "track_b", "track_id", "location",
                  "location_px", "pet_times", "reasons", "gap", "rel_speed", "approach_angle"}


def _keys(obj) -> set[str]:
    out: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(k)
            out |= _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _keys(v)
    return out


def _payload(n_dense=12, n_sparse=3, seed=0):
    rnd = random.Random(seed)
    events = []
    for i in range(n_dense):          # 12 sự kiện trong ô (0..10, 30..40), khung 0
        events.append({"event_id": f"D{i}", "frame_idx": 30 * i, "t": 10.0 * i,
                       "track_a": i, "track_b": i + 100, "location": [rnd.uniform(1, 9),
                       rnd.uniform(31, 39)], "location_px": [500, 300],
                       "conflict_type": "rear_end" if i < 9 else "crossing",
                       "risk_score": 60, "risk_level": "high" if i < 6 else "medium"})
    for i in range(n_sparse):         # 3 sự kiện lẻ ở ô khác: phải bị ẩn
        events.append({"event_id": f"S{i}", "frame_idx": 9000 + i, "t": 300.0 + i,
                       "track_a": 500 + i, "track_b": 600 + i, "location": [55.0, 12.0],
                       "location_px": [10, 10], "conflict_type": "head_on",
                       "risk_score": 90, "risk_level": "high"})
    behaviors = ([{"track_id": i, "label": "phanh_gap", "label_vi": "Phanh gấp"} for i in range(7)]
                 + [{"track_id": 99, "label": "vuot_den", "label_vi": "Vượt đèn"}])
    return {"summary": {"total_events": len(events),
                        "by_type": {"rear_end": 9, "crossing": 3, "head_on": 3}},
            "events": events, "behaviors": behaviors,
            "risk_map": {"bounds": {"x_min": 0}, "cells": [{"x": 1, "y": 2, "v": 1.0}],
                         "hotspots": [{"rank": 1, "x": 5, "y": 35, "event_count": 12, "label": "A"},
                                      {"rank": 2, "x": 55, "y": 12, "event_count": 3}]},
            "timeline": [{"t": 10.0 * i, "count": 1, "severe": 1} for i in range(15)]}


class TestAggregation:
    def test_small_cells_hidden_and_counted(self):
        v = public_view(_payload())
        assert len(v["buckets"]) == 1 and v["buckets"][0]["count"] == 12
        assert v["hidden_events"] == 3 and v["total_events"] == 15
        b = v["buckets"][0]
        assert b["cell_m"] == [0.0, 30.0, 10.0, 40.0] and b["window_s"] == [0.0, 900.0]
        assert b["by_type"] == {"crossing": None, "rear_end": 9}     # 3 < k => ẩn
        assert b["high_risk"] == 6

    def test_no_identifying_fields_anywhere(self):
        assert not (_keys(public_view(_payload())) & FORBIDDEN_KEYS)

    def test_timeline_is_15_minute_windows(self):
        v = public_view(_payload())
        assert v["timeline"] == [{"t": 0.0, "count": 15, "severe": 9}]
        # Khung có < k sự kiện bị ẩn (None), không lộ số nhỏ.
        p = _payload(n_dense=3, n_sparse=0)
        assert public_view(p)["timeline"] == [{"t": 0.0, "count": None, "severe": None}]

    def test_behaviors_only_counts_over_k(self):
        v = public_view(_payload())
        assert v["behavior_counts"] == {"Phanh gấp": 7}      # "Vượt đèn" chỉ 1 xe: ẩn

    def test_hotspots_below_k_dropped(self):
        rm = public_view(_payload())["risk_map"]
        assert [h["event_count"] for h in rm["hotspots"]] == [12]
        assert "label" not in rm["hotspots"][0]

    def test_summary_merges_small_types(self):
        s = public_summary(_payload()["summary"])
        assert s["by_type"] == {"rear_end": 9, "other": 6}

    def test_bad_locations_counted_as_hidden(self):
        p = _payload(n_dense=6, n_sparse=0)
        p["events"].append({"t": 1.0, "location": None})
        p["events"].append({"t": 1.0, "location": [float("nan"), 1.0]})
        v = public_view(p)
        assert v["hidden_events"] == 2 and v["buckets"][0]["count"] == 6


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from saferoad.dashboard.server import create_app

    monkeypatch.chdir(tmp_path)
    out = tmp_path / "data/outputs"
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps(_payload()), encoding="utf-8")
    users = tmp_path / "users.json"
    tok = add_user(users, "u_viewer", "viewer")
    cfg = Config()
    cfg.output_dir = str(out)
    app = create_app(cfg, results_path=str(out / "results.json"),
                     access=AccessControl(users, tmp_path / "a.jsonl"))
    c = TestClient(app)
    c.viewer = {"Authorization": f"Bearer {tok}"}
    return c


class TestApi:
    ENDPOINTS = ["/api/summary", "/api/events?limit=2000", "/api/riskmap", "/api/timeline",
                 "/api/behaviors"]

    def test_anonymous_gets_no_identifying_fields(self, app_client):
        for url in self.ENDPOINTS:
            r = app_client.get(url)
            assert r.status_code == 200, url
            leaked = _keys(r.json()) & FORBIDDEN_KEYS
            assert not leaked, (url, leaked)
            assert r.json().get("restricted") is True, url

    def test_anonymous_event_detail_refused(self, app_client):
        assert app_client.get("/api/event/D1").status_code == 401

    def test_anonymous_events_are_aggregated(self, app_client):
        j = app_client.get("/api/events").json()
        assert j["events"] == [] and j["public"]["buckets"][0]["count"] == 12
        assert j["public"]["hidden_events"] == 3

    def test_viewer_sees_detail(self, app_client):
        j = app_client.get("/api/events", headers=app_client.viewer).json()
        assert j["count"] == 15 and "track_a" in j["events"][0]
        assert app_client.get("/api/event/D1", headers=app_client.viewer).status_code == 200
        b = app_client.get("/api/behaviors", headers=app_client.viewer).json()
        assert len(b["behaviors"]) == 8
        assert app_client.get("/api/summary", headers=app_client.viewer).json()["restricted"] is False

    def test_public_role_has_no_events_permission(self):
        from saferoad.dashboard.access import PERMISSIONS
        assert PERMISSIONS["public"] == {"aggregate"}


def test_frontend_renders_public_view():
    html = (ROOT / "src/saferoad/dashboard/static/index.html").read_text(encoding="utf-8")
    assert "function renderPublic()" in html and "if (S.pub) renderPublic();" in html


@pytest.mark.skipif(shutil.which("node") is None, reason="cần Node để dựng trang tĩnh")
def test_static_site_exports_only_aggregates(tmp_path):
    root = tmp_path / "r"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/build_static_site.mjs", root / "scripts")
    (root / "configs").mkdir()
    shutil.copy2(ROOT / "configs/synthetic.yaml", root / "configs")
    (root / "data/outputs").mkdir(parents=True)
    res = root / "data/outputs/results.json"
    res.write_text(json.dumps(_payload()), encoding="utf-8")
    (root / "src/saferoad/dashboard/static").mkdir(parents=True)
    shutil.copy2(ROOT / "src/saferoad/dashboard/static/index.html",
                 root / "src/saferoad/dashboard/static")
    from saferoad.cli import main as cli_main
    assert cli_main(["public-view", "--results", str(res)]) == 0
    r = subprocess.run(["node", str(root / "scripts/build_static_site.mjs"), "site"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    data = root / "site/data"
    allkeys = set()
    for f in data.glob("*.json"):
        allkeys |= _keys(json.loads(f.read_text(encoding="utf-8")))
    assert not (allkeys & FORBIDDEN_KEYS), allkeys & FORBIDDEN_KEYS
    ev = json.loads((data / "events.json").read_text(encoding="utf-8"))
    assert ev["restricted"] and ev["public"]["buckets"][0]["count"] == 12
    # results.json đổi mà quên chạy lại public-view => không xuất số liệu sự kiện nào.
    res.write_text(json.dumps(_payload(seed=1)), encoding="utf-8")
    subprocess.run(["node", str(root / "scripts/build_static_site.mjs"), "site"],
                   capture_output=True, text=True, timeout=120, check=True)
    ev = json.loads((data / "events.json").read_text(encoding="utf-8"))
    assert ev["public"]["buckets"] == [] and ev["public"]["total_events"] == 0
