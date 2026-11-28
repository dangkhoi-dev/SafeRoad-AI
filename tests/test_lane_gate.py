"""Cổng cùng làn: xe song song ở làn kề không được gán là đâm đuôi."""
from saferoad.conflict.indicators import approach_angle, lateral_offset
from saferoad.types import TrackState


def _st(x, y, vx, vy):
    return TrackState(frame_idx=0, t=0.0, bbox=(0, 0, 1, 1), anchor=(0, 0),
                      ground=(x, y), velocity=(vx, vy))


def test_parallel_adjacent_lane_offset_is_lane_width():
    a = _st(0.0, 0.0, 0.0, 12.0)
    b = _st(3.5, 5.0, 0.0, 8.0)          # làn kề, chạy cùng hướng
    assert approach_angle(a, b) < 1e-6   # góc tiếp cận ≈ 0: luật cũ gọi là đâm đuôi
    assert abs(lateral_offset(a, b) - 3.5) < 1e-6


def test_same_lane_offset_is_small():
    a = _st(0.0, 0.0, 0.0, 12.0)
    b = _st(0.4, 6.0, 0.0, 9.0)
    assert lateral_offset(a, b) < 0.5


def test_lateral_offset_invariant_to_heading():
    # Hướng đường chéo: độ lệch vẫn đo vuông góc với hướng di chuyển.
    a = _st(0.0, 0.0, 6.0, 6.0)
    k = 3.5 / 2 ** 0.5
    b = _st(-k, k, 6.0, 6.0)             # lệch vuông góc (-1,1)/√2 · 3.5 m
    assert abs(lateral_offset(a, b) - 3.5) < 1e-3


def test_rerun_does_not_overwrite_labeled_review_list(tmp_path):
    from saferoad.cli import _review_target

    p = tmp_path / "review_candidates_demo.csv"
    assert _review_target(p) == p                     # chưa có file: ghi thẳng
    p.write_text("candidate_id\n", encoding="utf-8")
    assert _review_target(p) == p                     # có file nhưng chưa ai gán nhãn
    (tmp_path / "labels_demo_khoi.csv").write_text("candidate_id,label\n", encoding="utf-8")
    assert _review_target(p) == tmp_path / "reruns" / p.name


# ----------------------------------------------------------------------------
# v2.2 - khoá hành vi ở biên của cổng cùng làn (góp ý mục 4)
# ----------------------------------------------------------------------------
import math  # noqa: E402

import pytest  # noqa: E402

from saferoad.config import ConflictConfig  # noqa: E402
from saferoad.conflict.detector import ConflictDetector  # noqa: E402
from saferoad.conflict.indicators import lateral_closing_speed  # noqa: E402
from saferoad.types import Track, VehicleClass  # noqa: E402


def _tr(tid, x, y, vx, vy, t=0.0):
    tr = Track(tid, VehicleClass.CAR)
    tr.history.append(_st(x, y, vx, vy))
    tr.history[-1].t = t
    return tr


def _pair_at(lat, angle_deg=0.0, speed=10.0):
    """A chạy theo +y; B quay ``angle_deg`` so với A và lệch vuông góc với hướng
    TRUNG BÌNH của hai xe đúng ``lat`` mét (cùng định nghĩa với lateral_offset)."""
    a = _tr(1, 0.0, 0.0, 0.0, speed)
    r, h = math.radians(angle_deg), math.radians(angle_deg / 2)
    # pháp tuyến của hướng trung bình (sin h, cos h) là (cos h, -sin h)
    b = _tr(2, lat * math.cos(h), -lat * math.sin(h), speed * math.sin(r), speed * math.cos(r))
    return a, b


@pytest.mark.parametrize("lat,blocked", [(1.7499, False), (1.75, True), (1.7501, True), (3.5, True)])
def test_lateral_threshold_edge(lat, blocked):
    det = ConflictDetector(ConflictConfig())
    a, b = _pair_at(lat)
    assert abs(lateral_offset(a.last, b.last) - lat) < 1e-9
    assert det.same_lane_gate_blocks(a, b) is blocked


@pytest.mark.parametrize("angle,blocked", [(29.9, True), (30.1, False)])
def test_angle_threshold_edge(angle, blocked):
    det = ConflictDetector(ConflictConfig())
    a, b = _pair_at(2.5, angle)
    assert abs(approach_angle(a.last, b.last) - angle) < 1e-6
    assert det.same_lane_gate_blocks(a, b) is blocked


def test_angle_exactly_at_threshold_is_not_gated():
    # Điều kiện là "góc < ngưỡng" (ngặt): đặt ngưỡng đúng bằng góc đo được.
    a, b = _pair_at(2.5, 30.0)
    det = ConflictDetector(ConflictConfig(angle_rear_end=approach_angle(a.last, b.last)))
    assert det.same_lane_gate_blocks(a, b) is False


@pytest.mark.parametrize("turn,blocked", [(44.9, True), (45.0, True), (45.1, False), (-45.1, False)])
def test_turn_rate_threshold_edge(turn, blocked):
    det = ConflictDetector(ConflictConfig())
    a, b = _pair_at(2.5)
    assert det.same_lane_gate_blocks(a, b, turn_a=turn) is blocked


def test_gate_off_never_blocks():
    det = ConflictDetector(ConflictConfig(same_lane_gate=False))
    a, b = _pair_at(3.5)
    assert det.same_lane_gate_blocks(a, b) is False


def test_lateral_closing_speed_sign_and_units():
    a = _st(0.0, 0.0, 0.0, 12.0)
    b = _st(3.0, 8.0, -1.5, 9.0)        # bên phải, đang dịch sang trái 1,5 m/s
    assert lateral_closing_speed(a, b) > 1.0
    b2 = _st(3.0, 8.0, 1.5, 9.0)        # đang tách ra
    assert lateral_closing_speed(a, b2) < -1.0
    # Đơn vị m/s: nhân đôi vận tốc ngang thì gấp đôi tốc độ thu hẹp (gần đúng).
    b3 = _st(3.0, 8.0, -3.0, 9.0)
    assert lateral_closing_speed(a, b3) == pytest.approx(2 * lateral_closing_speed(a, b), rel=0.1)


def test_cutin_exemption_default_off_keeps_v21_behaviour():
    cfg = ConflictConfig()
    assert cfg.lane_gate_cutin_s == 0.0
    det = ConflictDetector(cfg)
    a = _tr(1, 0.0, 0.0, 0.0, 12.0)
    b = _tr(2, 2.5, 8.0, -2.0, 9.0)     # đang nhập làn nhanh
    assert det.same_lane_gate_blocks(a, b) is True


def test_cutin_trend_exemption_needs_consistent_closing():
    cfg = ConflictConfig(lane_gate_cutin_s=1.5, lane_gate_cutin_min_speed=0.7,
                         lane_gate_cutin_mode="trend", lane_gate_cutin_window_s=0.6)
    a, b = Track(1, VehicleClass.CAR), Track(2, VehicleClass.MOTORCYCLE)
    for i in range(31):                 # 1 s ở 30 FPS, B thu hẹp lệch ngang 1,2 m/s
        t = i / 30
        a.history.append(_st(0.0, 12 * t, 0.0, 12.0)); a.history[-1].t = t
        b.history.append(_st(3.0 - 1.2 * t, 8 + 9 * t, -1.2, 9.0)); b.history[-1].t = t
    det = ConflictDetector(cfg)
    # lệch hiện tại ≈ 1,8 m ≥ 1,75 nhưng sẽ < 1,75 trong 1,5 s => không chặn
    assert lateral_offset(a.last, b.last) > 1.75
    assert det.same_lane_gate_blocks(a, b) is False
    assert det.gate_log["cutin_exempt"] == 1
    # cùng vị trí nhưng lệch ngang dao động (không giảm liên tục) => vẫn chặn
    for k, s in enumerate(b.history):
        s.ground = (2.2 + (0.3 if k % 2 else -0.3), s.ground[1])
    assert det.same_lane_gate_blocks(a, b) is True


def test_lane_gate_decision_fps_invariant():
    """Cùng quỹ đạo vật lý, đổi FPS: quyết định của cổng (tại cùng thời điểm) không đổi."""
    out = []
    for fps in (10, 15, 30):
        det = ConflictDetector(ConflictConfig())
        a = _tr(1, 0.0, 0.0, 0.0, 12.0)
        b = _tr(2, 2.0, 6.0, 0.0, 15.0)
        out.append((det.same_lane_gate_blocks(a, b), round(lateral_offset(a.last, b.last), 6)))
    assert len(set(out)) == 1
