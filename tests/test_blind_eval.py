"""Công cụ đánh giá mù trên camera độc lập (góp ý mục 3)."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

from saferoad.evaluation.blind_labels import (
    camera_report,
    consensus,
    lock_config,
    match_events,
    read_labels,
)

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["event_id", "t_peak_s", "t_start_s", "t_end_s", "px_x", "px_y", "vehicle_a",
          "vehicle_b", "event_type", "reason", "reviewer", "watched_full_range", "note"]


def _labels(path, rows, who="a", watched="yes"):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({"reviewer": who, "watched_full_range": watched, **r})
        if not rows:
            w.writerow({"reviewer": who, "watched_full_range": watched})
    return path


def _lab(i, t, x=500, y=600, a="motorcycle", b="car", et="near_miss"):
    return {"event_id": f"L{i}", "t_peak_s": t, "px_x": x, "px_y": y, "vehicle_a": a,
            "vehicle_b": b, "event_type": et, "reason": "r"}


def _ev(i, t, x=500, y=600, a="car", b="motorcycle"):
    return {"event_id": f"CF{i}", "t": t, "location_px": [x, y], "cls_a": a, "cls_b": b}


def test_one_true_event_is_counted_once_and_duplicates_flagged(tmp_path):
    truth, _ = read_labels(_labels(tmp_path / "a.csv", [_lab(1, 10.0)]))
    m = match_events([_ev(1, 10.2), _ev(2, 11.0), _ev(3, 30.0)], truth)
    assert len(m["tp"]) == 1 and m["tp"][0]["event_id"] == "CF1"
    assert {f["event_id"]: f["duplicate_of"] for f in m["fp"]} == {"CF2": "L1", "CF3": None}
    assert m["fn"] == []


def test_vehicle_types_and_radius_must_match(tmp_path):
    truth, _ = read_labels(_labels(tmp_path / "a.csv", [_lab(1, 10.0)]))
    assert match_events([_ev(1, 10.0, a="car", b="car")], truth)["tp"] == []
    assert match_events([_ev(1, 10.0, x=900)], truth)["tp"] == []
    assert match_events([_ev(1, 12.5)], truth)["tp"] == []              # ngoài 2 s


def test_consensus_splits_agreed_and_disputed(tmp_path):
    a, wa = read_labels(_labels(tmp_path / "a.csv", [_lab(1, 10), _lab(2, 50), _lab(3, 80)], "a"))
    b, wb = read_labels(_labels(tmp_path / "b.csv", [_lab(1, 10.5), _lab(2, 50, et="collision")], "b"))
    c = consensus(a, b)
    assert wa and wb
    assert len(c["agreed"]) == 1 and len(c["disputed_type"]) == 1 and c["only_a"] == ["L3"]


def test_report_without_labels_is_pending_not_zero():
    row = camera_report({"camera_id": "c", "duration_s": 600, "clip_type": "continuous"},
                        [_ev(1, 3.0)], None)
    assert row["status"] == "cho_nhan" and "tp" not in row


def test_no_true_events_means_recall_unmeasured(tmp_path):
    truth, watched = read_labels(_labels(tmp_path / "a.csv", []))
    assert truth == [] and watched
    row = camera_report({"camera_id": "c", "duration_s": 1800, "clip_type": "continuous"},
                        [_ev(1, 3.0)], truth)
    assert row["recall"] is None and "recall chưa đo được" in row["recall_note"]
    assert row["false_alarms_per_hour"] == 2.0 and row["f1"] == 0.0
    curated = camera_report({"camera_id": "c", "duration_s": 60, "clip_type": "curated"}, [], truth)
    assert curated["false_alarms_per_hour"] is None        # clip chọn lọc không tính /giờ


def test_lock_config_records_gate_and_hashes():
    lock = lock_config(ROOT / "configs" / "street.yaml", None, ROOT)
    assert lock["lane_gate"]["lateral_half_width_m"] == 1.75
    assert lock["config_sha256"] and lock["source_tree_sha256"]
    json.dumps(lock, allow_nan=False)


def test_cli_end_to_end_gate_on_off(tmp_path):
    for v, evs in (("on", [_ev(1, 10.1)]), ("off", [_ev(1, 10.1), _ev(2, 40.0)])):
        p = tmp_path / v / "results.json"
        p.parent.mkdir()
        p.write_text(json.dumps({"events": evs}), encoding="utf-8")
    _labels(tmp_path / "la.csv", [_lab(1, 10.0)], "a")
    _labels(tmp_path / "lb.csv", [_lab(1, 10.3)], "b")
    man = {"clips": [{"clip_id": "x", "camera_id": "camX", "clip_type": "continuous",
                      "independence": "independent_camera", "duration_s": 3600,
                      "results_gate_on": "on/results.json", "results_gate_off": "off/results.json",
                      "labels": ["la.csv", "lb.csv"]}]}
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(man), encoding="utf-8")
    out = tmp_path / "rep.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "independent_eval.py"), "score",
                        "--manifest", str(tmp_path / "m.yaml"), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads(out.read_text(encoding="utf-8"))
    eff = rep["clips"][0]["gate_effect"]
    assert eff == {"false_alarms_removed": 1, "true_events_lost_by_gate": [], "true_events_kept": 1,
                   "true_events_gained": []}
    on = next(c for c in rep["per_camera"] if c["variant"] == "gate_on")
    assert on["tp"] == 1 and on["fp"] == 0 and on["false_alarms_per_hour"] == 0.0
