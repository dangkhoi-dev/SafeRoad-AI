"""Hồi quy cho các trường hợp biên của bộ chấm điểm (góp ý mục 2).

Mỗi test khoá đúng một nhánh trước đây bị xử lý sai:
* F1 của tập rỗng bị in thành 0;
* thời lượng 0/âm sinh NaN hoặc tỉ lệ âm trong ``reconciliation``;
* nhãn near-miss có TTC = +inf (chỉ thoả PET) không thuộc dải TTC nào;
* kappa không xác định bị gắn ``kappa_ok = True``;
* "bỏ sót = 0" không phân biệt được với "chưa rà toàn video".
"""
from __future__ import annotations

import csv
import json
import math

import pytest

from saferoad.conflict.geometry import NO_COLLISION
from saferoad.evaluation.real_conflicts import score_reviewed
from saferoad.evaluation.scoring import (
    ScoreDetail,
    f1_score,
    reconciliation,
    summary_metrics,
    ttc_bands,
    validate_duration,
)
from saferoad.types import ConflictEvent, ConflictType, GroundTruthConflict, RiskLevel, VehicleClass


def _ev(i: int, t: float = 1.0, ttc: float | None = 1.0) -> ConflictEvent:
    return ConflictEvent(
        event_id=f"E{i}", frame_idx=int(t * 30), t=t, track_a=i, track_b=i + 100,
        cls_a=VehicleClass.CAR, cls_b=VehicleClass.CAR, ttc=ttc, pet=None,
        conflict_type=ConflictType.REAR_END, risk_score=50.0, risk_level=RiskLevel.MEDIUM,
        location=(0.0, 0.0), location_px=(0.0, 0.0), approach_angle=0.0, rel_speed=5.0, gap=1.0)


def _gt(i: int, ttc: float, kind: str = "near_miss", t: float = 1.0) -> GroundTruthConflict:
    return GroundTruthConflict(t=t, track_a=i, track_b=i + 100, ttc=ttc, kind=kind)


def _detail(tp: int = 0, fp: int = 0, fn: int = 0) -> ScoreDetail:
    d = ScoreDetail()
    d.matched = [(_ev(k), _gt(k, 1.0), 0.0) for k in range(tp)]
    d.fp_mapped = [_ev(1000 + k) for k in range(fp)]
    d.missed = [_gt(2000 + k, 1.0) for k in range(fn)]
    d.n_gt = tp + fn
    d.n_pred_total = tp + fp
    return d


# --------------------------------------------------------------------- F1 ---- #
class TestF1:
    def test_empty_set_is_undefined_not_zero(self):
        assert f1_score(0, 0, 0) is None
        m = summary_metrics(_detail())
        assert m["f1"] is None
        assert m["precision"]["value"] is None and m["recall"]["value"] is None

    def test_only_fp_gives_zero(self):
        assert f1_score(0, 3, 0) == 0.0
        assert summary_metrics(_detail(fp=3))["f1"] == 0.0

    def test_only_fn_gives_zero(self):
        assert f1_score(0, 0, 4) == 0.0
        assert summary_metrics(_detail(fn=4))["f1"] == 0.0

    def test_direct_formula_matches_harmonic_mean(self):
        # 2TP / (2TP + FP + FN) = 2·3 / (6 + 2 + 1) = 0.6667
        m = summary_metrics(_detail(tp=3, fp=2, fn=1))
        assert m["f1"] == pytest.approx(0.6667, abs=1e-4)
        assert m["f1_counts"] == {"tp": 3, "fp": 2, "fn": 1}


# ------------------------------------------------------- reconciliation ---- #
class TestReconciliationDuration:
    FUNNEL = {"episodes_opened": 1, "emitted": 1}

    def test_zero_duration_gives_null_rates_and_strict_json(self):
        rep = reconciliation(_detail(tp=1), self.FUNNEL, 1, 0.0)
        ph = rep["per_hour"]
        assert ph["false_alarms_per_hour"] is None
        assert ph["misses_per_hour"] is None
        assert ph["alerts_per_hour"] is None
        assert ph["hours"] == 0.0
        json.dumps(rep, allow_nan=False)          # không được có NaN/Infinity

    @pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), None, "60"])
    def test_invalid_duration_is_an_input_error(self, bad):
        with pytest.raises(ValueError):
            reconciliation(_detail(tp=1), self.FUNNEL, 1, bad)

    def test_validate_duration_accepts_int_and_float(self):
        assert validate_duration(60) == 60.0
        assert validate_duration(0.5) == 0.5

    def test_positive_duration_rates(self):
        rep = reconciliation(_detail(tp=1, fp=2, fn=1), {"episodes_opened": 3, "emitted": 3}, 3, 1800.0)
        assert rep["per_hour"]["false_alarms_per_hour"] == 4.0
        assert rep["per_hour"]["misses_per_hour"] == 2.0


# ------------------------------------------------------------ TTC bands ---- #
class TestTtcBands:
    def test_infinite_ttc_pet_only_label_counted_once(self):
        # Đây đúng là giá trị mà simulator/hệ thống dùng cho "không dự đoán va chạm".
        assert math.isinf(NO_COLLISION)
        gts = [_gt(1, 0.5), _gt(2, 1.2), _gt(3, 2.0), _gt(4, 2.7), _gt(5, 3.0),
               _gt(6, NO_COLLISION), _gt(7, float("inf")), _gt(8, 1.0, kind="collision")]
        d = ScoreDetail(n_gt=len(gts))
        d.matched = [(_ev(6, ttc=None), gts[5], 0.0)]
        d.missed = [g for g in gts if g is not gts[5]]
        rows = ttc_bands(d, gts)
        near = [g for g in gts if g.kind == "near_miss"]
        assert sum(r["recall"]["den"] for r in rows) == len(near)   # mỗi nhãn đúng một lần
        last = rows[4]
        assert last["recall"]["den"] == 3        # 3.0, inf, inf
        assert last["recall"]["num"] == 1
        assert last["ttc_mae"] is None           # không tính sai số TTC với inf
        assert all("excluded_reason" not in r for r in rows)

    def test_band_edges(self):
        gts = [_gt(1, 0.999), _gt(2, 1.0), _gt(3, 1.5), _gt(4, 2.5), _gt(5, 2.9999)]
        d = ScoreDetail(n_gt=len(gts), missed=list(gts))
        dens = [r["recall"]["den"] for r in ttc_bands(d, gts)]
        assert dens == [1, 1, 1, 2, 0]

    def test_invalid_ttc_is_reported_not_dropped(self):
        gts = [_gt(1, float("nan")), _gt(2, -0.1), _gt(3, 0.5)]
        d = ScoreDetail(n_gt=len(gts), missed=list(gts))
        rows = ttc_bands(d, gts)
        assert sum(r["recall"]["den"] for r in rows) == 3
        assert rows[-1]["recall"]["den"] == 2
        assert "excluded_reason" in rows[-1]


# ------------------------------------------------------ kappa / bỏ sót ---- #
def _write_review(tmp_path, labels_a, labels_b):
    cands = tmp_path / "review_candidates_x.csv"
    with open(cands, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["candidate_id", "source"])
        w.writeheader()
        for i in range(len(labels_a)):
            w.writerow({"candidate_id": f"C{i}", "source": "system"})
    files = []
    for who, labs in (("a", labels_a), ("b", labels_b)):
        p = tmp_path / f"labels_x_{who}.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["candidate_id", "label"])
            w.writeheader()
            for i, lab in enumerate(labs):
                w.writerow({"candidate_id": f"C{i}", "label": lab})
        files.append(p)
    return cands, files


class TestKappaTriState:
    def test_all_normal_is_undefined_not_pass(self, tmp_path):
        c, f = _write_review(tmp_path, ["normal"] * 11, ["normal"] * 11)
        rep = score_reviewed(c, f, 441.54, None)
        assert rep["kappa_5class"] is None
        assert rep["kappa_status"] == "undefined"
        assert rep["kappa_ok"] is None                    # KHÔNG còn True
        assert rep["agreement_text"] == "đồng thuận thô 11/11, kappa không xác định"
        assert rep["raw_agreement_count"] == {"value": 1.0, "num": 11, "den": 11}

    def test_pass_and_fail(self, tmp_path):
        c, f = _write_review(tmp_path, ["normal", "near_miss"] * 4, ["normal", "near_miss"] * 4)
        assert score_reviewed(c, f, 60.0)["kappa_status"] == "pass"
        c, f = _write_review(tmp_path, ["normal", "near_miss"] * 4, ["near_miss", "normal"] * 4)
        rep = score_reviewed(c, f, 60.0)
        assert rep["kappa_status"] == "fail" and rep["kappa_ok"] is False


class TestMissReviewStates:
    def test_not_reviewed_has_no_full_video_recall(self, tmp_path):
        c, f = _write_review(tmp_path, ["near_miss", "normal"], ["near_miss", "normal"])
        rep = score_reviewed(c, f, 60.0)                  # mặc định: chưa rà toàn video
        assert rep["miss_review"]["status"] == "not_reviewed"
        assert rep["recall"] is None
        assert rep["misses_per_hour"] is None
        assert rep["recall_within_candidates"]["value"] == 1.0

    def test_reviewed_zero_vs_reviewed_n(self, tmp_path):
        c, f = _write_review(tmp_path, ["near_miss", "normal"], ["near_miss", "normal"])
        r0 = score_reviewed(c, f, 3600.0, 0)
        assert r0["miss_review"]["status"] == "reviewed_none_found"
        assert r0["recall"] == {"value": 1.0, "num": 1, "den": 1}
        assert r0["misses_per_hour"] == 0.0
        r2 = score_reviewed(c, f, 3600.0, 2)
        assert r2["miss_review"]["status"] == "reviewed_found"
        assert r2["recall"] == {"value": 0.3333, "num": 1, "den": 3}
        assert r2["misses_per_hour"] == 2.0

    def test_bad_duration_and_negative_missed_rejected(self, tmp_path):
        c, f = _write_review(tmp_path, ["normal"], ["normal"])
        with pytest.raises(ValueError):
            score_reviewed(c, f, -5.0, 0)
        with pytest.raises(ValueError):
            score_reviewed(c, f, 60.0, -1)
        rep = score_reviewed(c, f, 0.0, 0)
        assert rep["false_alarms_per_hour"] is None
        json.dumps(rep, allow_nan=False)


def test_readme_and_report_never_render_undefined_as_pass_or_zero():
    """Tầng hiển thị: kappa không xác định / F1 None không được thành "đạt" hay 0."""
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("brt", root / "scripts" / "build_readme_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    legacy = {"kappa_5class": None, "raw_agreement": 1.0, "n_pairs_for_kappa": 11, "kappa_ok": True,
              "extra_missed": None}
    assert mod.kappa_txt(legacy) == "không xác định (đồng thuận thô 11/11)"
    assert mod.miss_txt(legacy) == "chưa rà toàn video"
    assert mod.miss_txt({"extra_missed": 0}) == "đã rà, 0 ca"
    assert mod.f1t(None) == "không xác định"
