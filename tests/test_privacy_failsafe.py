"""Kiểm thử các ca làm mờ THẤT BẠI, và các ca CHE QUÁ TAY (v2.2).

Mỗi ca dựng khung có "biển số"/"khuôn mặt" giả (chữ/hoa văn tần số cao) rồi đo
bằng ``privacy.verify`` xem vùng đó còn giữ chi tiết hay không. Hai chiều đều được
khoá lại bằng test:

* **không lộ** - detector hụt, lệch, lỗi, cảnh tối... vẫn không lộ biển số/mặt;
* **không che quá tay** - vùng che chỉ quanh biển số/đầu người, không che cả xe,
  không che kín camera khi lưu lượng giảm, cảnh tối hay detector hụt cả khung.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from saferoad.config import PrivacyConfig
from saferoad.privacy.anonymize import (
    Anonymizer, anonymize_video, is_anonymized, is_servable, is_synthetic, marker_path,
    obscure, write_marker,
)
from saferoad.privacy.verify import audit_frames, detail_retention, is_leak
from saferoad.types import Detection, VehicleClass

W, H = 640, 360
_BG = None


def _background() -> np.ndarray:
    global _BG
    if _BG is None:
        rng = np.random.default_rng(1234)
        _BG = np.full((H, W, 3), 110, np.uint8) + rng.integers(0, 6, (H, W, 3), dtype=np.uint8)
    return _BG


def _scene(car_x: float = 200.0, ped_x: float = 480.0, seed: int = 0):
    """Nền cố định (camera đứng yên) + xe có biển số chữ + người có mặt hoa văn."""
    rng = np.random.default_rng(seed)
    f = _background().copy()
    car = (car_x, 150.0, car_x + 120.0, 250.0)
    x1, y1, x2, y2 = (int(v) for v in car)
    cv2.rectangle(f, (x1, y1), (x2, y2), (180, 120, 60), -1)
    plate = (x1 + 30, y1 + 70, x1 + 90, y1 + 90)
    cv2.rectangle(f, plate[:2], plate[2:], (240, 240, 240), -1)
    cv2.putText(f, "51F-88", (plate[0] + 2, plate[3] - 4), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (10, 10, 10), 1, cv2.LINE_AA)
    ped = (ped_x, 120.0, ped_x + 40.0, 260.0)
    px1, py1 = int(ped[0]), int(ped[1])
    cv2.rectangle(f, (px1, py1), (px1 + 40, py1 + 140), (90, 60, 160), -1)
    face = (px1 + 10, py1 + 4, px1 + 30, py1 + 30)
    patch = rng.integers(0, 255, (face[3] - face[1], face[2] - face[0], 3), dtype=np.uint8)
    f[face[1]:face[3], face[0]:face[2]] = patch
    dets = [Detection(car, 0.9, VehicleClass.CAR), Detection(ped, 0.9, VehicleClass.PEDESTRIAN)]
    return f, dets, [plate, face]


def cfg(**kw) -> PrivacyConfig:
    base = dict(enabled=True)
    base.update(kw)
    return PrivacyConfig(**base)


def _warm(anon: Anonymizer, n: int = 30) -> None:
    """Cho lớp chuyển động học nền trống (camera cố định) trước khi vào ca thử."""
    for _ in range(n):
        anon.apply(_background().copy(), [])


def _masked_frac(anon: Anonymizer, box) -> float:
    x1, y1, x2, y2 = (int(v) for v in box)
    return float(anon.last_mask[y1:y2, x1:x2].mean())


# --------------------------------------------------------------------------- #
class TestMetric:
    def test_unblurred_region_is_leak(self):
        f, _, gt = _scene()
        assert detail_retention(f, f, gt[0]) > 0.95
        assert is_leak(f, f, gt[0])

    def test_pixelated_region_is_not_leak(self):
        f, _, gt = _scene()
        out = f.copy()
        for box in gt:
            obscure(out, box, "pixelate")
            assert not is_leak(f, out, box)

    @pytest.mark.parametrize("method", ["pixelate", "gaussian", "fill"])
    def test_every_method_removes_detail_on_large_plate(self, method):
        f = np.full((300, 400, 3), 120, np.uint8)
        cv2.putText(f, "51F-888.88", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        box = (10, 100, 390, 190)
        out = f.copy()
        obscure(out, box, method)
        assert not is_leak(f, out, box)

    def test_faint_blob_is_not_counted_as_readable(self):
        # Hồi quy v2.1: phép đo cũ chỉ dùng tương quan nên một gợn sáng mờ cùng chỗ
        # với tấm biển (không đọc được) cũng bị tính là lộ.
        f = np.full((60, 120, 3), 90, np.uint8)
        cv2.rectangle(f, (40, 25), (80, 35), (240, 240, 240), -1)
        cv2.putText(f, "SIM", (44, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
        out = f.copy()
        obscure(out, (20, 10, 100, 50), "pixelate")
        assert not is_leak(f, out, (40, 25, 80, 35))


# --------------------------------------------------------------------------- #
class TestTightRegions:
    """v2.2: che vừa khít - người dùng phản ánh v2.1 che quá rộng."""

    def test_car_masks_plate_band_not_whole_car(self):
        # v2.1 che cả bbox với xe thấp hơn 64 px và dải biển số nới 20%. v2.2: phần
        # nóc/kính (nửa trên bbox) phải còn nhìn thấy.
        f, dets, gt = _scene()
        anon = Anonymizer(cfg(motion=False))
        out = anon.apply(f, dets[:1])
        assert not is_leak(f, out, gt[0])
        x1, y1, x2, y2 = dets[0].bbox
        assert _masked_frac(anon, (x1, y1, x2, y1 + 0.30 * (y2 - y1))) == 0.0
        assert _masked_frac(anon, dets[0].bbox) < 0.75

    def test_pedestrian_masks_head_not_body(self):
        f, dets, gt = _scene()
        anon = Anonymizer(cfg(motion=False))
        out = anon.apply(f, dets[1:])
        assert not is_leak(f, out, gt[1])
        x1, y1, x2, y2 = dets[1].bbox
        legs = (x1, y1 + 0.5 * (y2 - y1), x2, y2)
        assert _masked_frac(anon, legs) == 0.0

    def test_small_far_vehicle_not_fully_masked(self):
        # v2.1 che CẢ bbox khi cao < 64 px - tức đa số xe trên camera 720p.
        anon = Anonymizer(cfg(motion=False))
        box = (300.0, 100.0, 360.0, 150.0)                      # xe 60×50 px
        anon.apply(_background().copy(), [Detection(box, 0.8, VehicleClass.CAR)])
        assert _masked_frac(anon, (300, 100, 360, 110)) == 0.0  # 20% trên còn thấy
        assert _masked_frac(anon, box) < 0.85

    def test_tiny_object_still_gets_min_region(self):
        f = _background().copy()
        box = (300.0, 40.0, 314.0, 52.0)                        # 14×12 px, rất xa
        f[44:50, 302:312] = np.random.default_rng(1).integers(0, 255, (6, 10, 3))
        anon = Anonymizer(cfg(motion=False))
        out = anon.apply(f, [Detection(box, 0.3, VehicleClass.MOTORCYCLE)])
        assert not is_leak(f, out, (302, 44, 312, 50))

    def test_bbox_offset_plate_still_covered(self):
        # Bbox lệch 8 px ngang + 10 px dọc (≈10% xe): lề nhỏ vẫn phủ biển số.
        f, dets, gt = _scene()
        x1, y1, x2, y2 = dets[0].bbox
        shifted = [Detection((x1 + 8, y1 - 10, x2 + 8, y2 - 10), 0.6, VehicleClass.CAR)]
        old = Anonymizer(cfg(mode="legacy", plate_band=(0.55, 0.95))).apply(f, shifted)
        new = Anonymizer(cfg(motion=False)).apply(f, shifted)
        assert not is_leak(f, new, gt[0])
        assert detail_retention(f, old, gt[0]) >= detail_retention(f, new, gt[0])


# --------------------------------------------------------------------------- #
class TestDetectorMissCases:
    def _run(self, anon: Anonymizer, seq):
        pairs = []
        for i, (frame, dets, gt) in enumerate(seq):
            pairs.append((i, frame, anon.apply(frame, dets), gt))
        return audit_frames(pairs)

    def test_intermittent_miss_leaks_in_legacy_but_not_v22(self):
        seq = []
        for i in range(14):
            f, dets, gt = _scene(car_x=150 + 4 * i, ped_x=480 - 2 * i, seed=i)
            seq.append((f, [] if 5 <= i < 9 else dets, gt))
        assert self._run(Anonymizer(cfg(mode="legacy")), seq)["leaked_frames"] >= 4
        # Clip 14 frame ngắn hơn thời gian học nền: tắt che kín lúc học nền để đo đúng
        # phần bám vết (ca che kín lúc học nền có test riêng bên dưới).
        anon = Anonymizer(cfg(warmup_fallback=False))
        assert self._run(anon, seq)["leaked_regions"] == 0
        assert anon.stats["fallback_frames"] == 0              # không che toàn khung

    def test_moving_object_prediction_follows_motion(self):
        seq = []
        for i in range(16):
            f, dets, gt = _scene(car_x=60 + 12 * i, seed=i)
            if 8 <= i < 14:
                dets = [d for d in dets if d.cls is VehicleClass.PEDESTRIAN]
            seq.append((f, dets, gt[:1]))
        assert self._run(Anonymizer(cfg(motion=False)), seq)["leaked_regions"] == 0

    def test_held_region_is_plate_band_not_whole_bbox(self):
        anon = Anonymizer(cfg(motion=False))
        f, dets, _ = _scene()
        anon.apply(f, dets[:1])
        anon.apply(f, [])
        held = [b for k, b in anon.last_regions if k == "held"]
        assert held
        x1, y1, x2, y2 = dets[0].bbox
        # v2.1 che cả bbox (cộng lề tăng dần); v2.2 chỉ che vùng biển số dự đoán.
        assert _masked_frac(anon, (x1, y1, x2, y1 + 0.25 * (y2 - y1))) == 0.0

    def test_hold_expires(self):
        anon = Anonymizer(cfg(hold_frames=3, motion=False))
        f, dets, _ = _scene()
        anon.apply(f, dets)
        for _ in range(3):
            anon.apply(f, [])
            assert any(k == "held" for k, _ in anon.last_regions)
        anon.apply(f, [])
        assert not any(k == "held" for k, _ in anon.last_regions)

    def test_stationary_object_held_longer(self):
        # Hồi quy (seed 11, frame 270-285): xe máy đứng chờ đèn, detector mất 0,5 s
        # => hết hold 15 frame là lộ, mà lớp chuyển động không thấy vật đứng yên.
        anon = Anonymizer(cfg(motion=False))
        f, dets, gt = _scene()
        for _ in range(10):
            anon.apply(f, dets)
        for _ in range(60):                                  # mất dấu 2 s
            out = anon.apply(f, [])
        assert all(not is_leak(f, out, b) for b in gt)

    def test_moving_object_hold_is_short(self):
        anon = Anonymizer(cfg(motion=False))
        for i in range(10):
            f, dets, _ = _scene(car_x=100 + 8 * i, seed=i)
            anon.apply(f, dets[:1])
        for _ in range(cfg().hold_frames + 2):
            anon.apply(_background().copy(), [])
        assert not any(k == "held" for k, _ in anon.last_regions)

    def test_one_frame_bbox_jump_still_covers_face(self):
        # Hồi quy (seed 23 frame 269 và 315, seed 11 frame 585): detector trả bbox co
        # lại, mép trên tụt 13-16 px (~1/3 chiều cao đối tượng) trong ĐÚNG 1 frame =>
        # dải mặt trượt xuống, lộ hàng mắt. Ở đây tụt 45/140 px (cùng tỉ lệ).
        # v2.2 che hợp của bbox mới và vị trí dự đoán từ vết đã ổn định.
        f, dets, gt = _scene()
        ped = dets[1]
        x1, y1, x2, y2 = ped.bbox
        bad = Detection((x1, y1 + 45, x2, y2 - 20), 0.5, VehicleClass.PEDESTRIAN)
        no_union = Anonymizer(cfg(motion=False, track_union=False))
        anon = Anonymizer(cfg(motion=False))
        for a in (no_union, anon):
            for _ in range(5):
                a.apply(f, [ped])
        # Vết ổn định thì không thêm vùng nào (không tốn diện tích che).
        assert not any(k == "held" for k, _ in anon.last_regions)
        assert is_leak(f, no_union.apply(f, [bad]), gt[1])
        assert not is_leak(f, anon.apply(f, [bad]), gt[1])

    def test_occluded_object_held_while_covering_object_detected(self):
        # Hồi quy (seed 23 frame 358): xe máy chạy sát ô tô, detector mất xe máy 0,6 s
        # (bị che / NMS gộp hai bbox). Lớp chuyển động coi vùng trong bbox ô tô là "đã
        # biết" nên không bù; hết hold 15 frame là lộ nửa trên biển xe máy.
        def frame(i):
            f = _background().copy()
            dx = 3 * i
            car = (100.0 + dx, 100.0, 400.0 + dx, 340.0)
            bike = (250.0 + dx, 105.0, 290.0 + dx, 175.0)
            cv2.rectangle(f, (int(car[0]), 100), (int(car[2]), 340), (60, 90, 170), -1)
            cv2.rectangle(f, (int(bike[0]), 105), (int(bike[2]), 175), (40, 40, 40), -1)
            plate = (int(bike[0]) + 4, 148, int(bike[0]) + 36, 164)
            cv2.rectangle(f, plate[:2], plate[2:], (240, 240, 240), -1)
            cv2.putText(f, "29X1", (plate[0] + 1, plate[3] - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (10, 10, 10), 1, cv2.LINE_AA)
            return f, Detection(car, 0.9, VehicleClass.CAR), \
                Detection(bike, 0.8, VehicleClass.MOTORCYCLE), plate

        def run(c):
            anon = Anonymizer(c)
            for i in range(6):
                f, car, bike, _ = frame(i)
                anon.apply(f, [car, bike])
            for i in range(6, 46):                          # mất xe máy 40 frame
                f, car, _bike, plate = frame(i)
                out = anon.apply(f, [car])
            return is_leak(f, out, plate)

        # Ca đối chứng: tắt mọi lớp khác cũng phủ được chỗ này (kính lái ô tô, neo vật
        # dừng của v2.3) để chứng minh riêng cơ chế giữ khi bị che.
        assert run(cfg(motion=False, hold_occluded_frames=0, windshield=False, stop_anchor=False))
        assert not run(cfg(motion=False, windshield=False, stop_anchor=False))
        assert not run(cfg(motion=False))

    def test_never_detected_moving_object_caught_by_motion_layer(self):
        # Ca rò rỉ còn lại của v2.1: detector KHÔNG lần nào thấy đối tượng.
        anon = Anonymizer(cfg())
        _warm(anon)
        warm_full = anon.stats["fallback_frames"]      # che kín lúc học nền (v2.3)
        leaks = 0
        for i in range(12):
            f, _dets, gt = _scene(car_x=100 + 10 * i, seed=i)
            out = anon.apply(f, [])
            leaks += sum(is_leak(f, out, b) for b in gt)
        assert leaks == 0
        assert anon.stats["motion_regions"] > 0 and anon.stats["fallback_frames"] == warm_full
        # Che theo blob, không phải cả khung.
        assert anon.last_area_frac < 0.25


# --------------------------------------------------------------------------- #
class TestNoFullFrameBlackout:
    """v2.1 che kín camera quá thường xuyên. v2.2 chỉ che toàn khung khi hết cách."""

    def test_detector_error_uses_motion_layer_not_full_frame(self):
        anon = Anonymizer(cfg())
        _warm(anon)
        f, _, gt = _scene()
        out = anon.apply(f, None)
        assert anon.last_fallback is None
        assert all(not is_leak(f, out, b) for b in gt)
        assert anon.last_area_frac < 0.3

    def test_detector_error_before_motion_ready_falls_back_to_full_frame(self):
        anon = Anonymizer(cfg())
        f, _, gt = _scene()
        out = anon.apply(f, None)
        assert anon.last_fallback == "detector_error_no_motion"
        assert all(not is_leak(f, out, b) for b in gt)

    def test_detector_error_motion_disabled_full_frame(self):
        anon = Anonymizer(cfg(motion=False))
        anon.apply(_scene()[0], None)
        assert anon.last_fallback == "detector_error_no_motion"

    def test_traffic_drop_is_not_a_blackout(self):
        # Lưu lượng giảm tự nhiên (4 đối tượng -> 0) KHÔNG được che kín camera.
        anon = Anonymizer(cfg(dropout_window=6, dropout_min_prev=2))
        _warm(anon)
        for i in range(6):
            f, dets, _ = _scene(seed=i)
            anon.apply(f, dets + dets)
        out = anon.apply(_background().copy(), [])
        assert anon.last_fallback is None and out is not None
        assert anon.last_area_frac < 0.2
        assert anon.stats["dropout_events"] >= 1

    def test_dark_frame_not_blacked_out_by_default(self):
        f, dets, gt = _scene()
        dark = (f * 0.1).astype(np.uint8)
        anon = Anonymizer(cfg(motion=False))
        out = anon.apply(dark, dets)
        assert anon.last_fallback is None
        assert anon.last_area_frac < 0.15
        assert not is_leak(dark, out, gt[0])

    def test_dark_full_frame_still_available_as_option(self):
        f, dets, _ = _scene()
        anon = Anonymizer(cfg(motion=False, min_brightness=20))
        anon.apply((f * 0.1).astype(np.uint8), dets)
        assert anon.last_fallback == "too_dark"

    def test_camera_shake_invalidates_motion_layer(self):
        rng = np.random.default_rng(7)
        textured = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (5, 5), 0)
        for detections in ([], None):
            anon = Anonymizer(cfg())
            for _ in range(30):
                anon.apply(textured.copy(), [])
            shaken = np.roll(textured, 25, axis=1)           # rung mạnh => tiền cảnh khắp nơi
            anon.apply(shaken, detections)
            assert anon.last_motion_ok is False              # không tin blob ở frame này
        # Rung + detector lỗi => hết cách => che toàn khung.
        assert anon.last_fallback == "detector_error_no_motion"

    def test_motion_layer_recovers_after_lighting_change(self):
        # Hồi quy (seed 37, frame 435): trời tối đột ngột => tiền cảnh khắp khung =>
        # lớp chuyển động tắt. Phải học lại nhanh thay vì tắt hàng chục giây.
        # (Đường học lại này dùng khi tắt cân bằng sáng của v2.3.)
        anon = Anonymizer(cfg(motion_normalize=False))
        _warm(anon)
        dark_bg = (_background() * 0.3).astype(np.uint8)
        anon.apply(dark_bg, [])
        assert anon.last_motion_ok is False
        ok_after = None
        for i in range(12):
            anon.apply(dark_bg.copy(), [])
            if anon.last_motion_ok:
                ok_after = i + 1
                break
        assert ok_after is not None and ok_after <= 8

    def test_normalized_motion_layer_survives_sudden_dark(self):
        # v2.3: cân bằng sáng => cảnh tối đột ngột không làm lớp chuyển động mù.
        anon = Anonymizer(cfg())
        _warm(anon)
        dark_bg = (_background() * 0.12).astype(np.uint8)
        anon.apply(dark_bg, [])
        anon.apply(dark_bg.copy(), [])
        assert anon.last_motion_ok is True and anon._motion.gain > 5

    def test_dark_undetected_pedestrian_covered(self):
        # Hồi quy seed 101 (bản đánh giá): người đi bộ #34, frame 457-459, cảnh tối
        # (×0,12), detector không thấy => v2.2 lộ mặt (giữ chi tiết 1,0).
        anon = Anonymizer(cfg())
        _warm(anon)
        leaks = 0
        for i in range(14):
            f, _dets, gt = _scene(car_x=-400, ped_x=300 + 4 * i, seed=i)
            f = (f * 0.12).astype(np.uint8)
            out = anon.apply(f, [])
            if anon.last_fallback:                     # vài frame che kín lúc đổi sáng
                continue
            leaks += int(is_leak(f, out, gt[1]))
        assert leaks == 0

    def test_warmup_frames_fully_masked(self):
        # v2.3: lúc lớp chuyển động chưa học xong nền, detector hụt là lộ => che kín.
        anon = Anonymizer(cfg(motion_warmup=5))
        f, dets, _ = _scene()
        reasons = []
        for _ in range(9):
            anon.apply(f, [])
            reasons.append(anon.last_fallback)
        assert reasons[:5] == ["motion_warmup"] * 5 and reasons[-1] is None

    def test_drop_mode_returns_none(self):
        anon = Anonymizer(cfg(fallback="drop", motion=False))
        assert anon.apply(_scene()[0], None) is None
        assert anon.stats["dropped_frames"] == 1

    def test_fallback_hold_then_recovers(self):
        anon = Anonymizer(cfg(motion=False, fallback_hold=2))
        f, dets, _ = _scene()
        anon.apply(f, None)
        anon.apply(f, dets)
        assert anon.last_fallback == "fallback_hold"
        anon.apply(f, dets)
        anon.apply(f, dets)
        assert anon.last_fallback is None


# --------------------------------------------------------------------------- #
class TestVideoAndMarker:
    def _video(self, path, n=6):
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        for i in range(n):
            wr.write(_scene(seed=i)[0])
        wr.release()

    def test_anonymize_video_survives_detector_crash(self, tmp_path):
        src = tmp_path / "in.mp4"
        self._video(src)

        class Flaky:
            def detect(self, frame, idx):
                if idx == 3:
                    raise RuntimeError("GPU hết bộ nhớ")
                return _scene(seed=idx)[1]

        out = tmp_path / "out.mp4"
        stats = anonymize_video(str(src), str(out), Flaky(), cfg(), progress_every=0)
        assert stats["frames"] == 6 and stats["detector_errors"] == 1
        assert is_anonymized(out)
        assert not list(tmp_path.glob("*.part*"))

    def test_interrupted_anonymization_leaves_no_marked_file(self, tmp_path):
        src = tmp_path / "in.mp4"
        self._video(src)
        out = tmp_path / "out.mp4"

        class Boom:
            def detect(self, frame, idx):
                if idx == 2:
                    raise KeyboardInterrupt
                return []

        with pytest.raises(KeyboardInterrupt):
            anonymize_video(str(src), str(out), Boom(), cfg(), progress_every=0)
        assert not out.exists() and not marker_path(out).exists()
        assert not list(tmp_path.glob("*.part*"))

    def test_marker_bound_to_file_content(self, tmp_path):
        v = tmp_path / "a.mp4"
        v.write_bytes(b"anonymized-bytes")
        write_marker(v, cfg())
        assert is_anonymized(v) and is_servable(v)
        v.write_bytes(b"swapped-raw-video")
        assert not is_anonymized(v) and not is_servable(v)

    def test_no_marker_not_servable(self, tmp_path):
        v = tmp_path / "raw.mp4"
        v.write_bytes(b"raw")
        assert not is_servable(v)

    def test_synthetic_marker(self, tmp_path):
        v = tmp_path / "sim.mp4"
        v.write_bytes(b"sim")
        write_marker(v, cfg(), synthetic=True)
        meta = json.loads(marker_path(v).read_text(encoding="utf-8"))
        assert meta["synthetic"] and not meta["anonymized"]
        assert is_servable(v) and is_synthetic(v) and not is_anonymized(v)


# --------------------------------------------------------------------------- #
class TestPipelineIntegration:
    def _run(self, tmp_path, detector_factory, allow_unblurred=False, privacy=False,
             simulator_marker=False):
        from saferoad.config import Config
        from saferoad.pipeline.runner import Pipeline

        src = tmp_path / "v.mp4"
        wr = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        per = {}
        for i in range(8):
            f, dets, _ = _scene(car_x=150 + 3 * i, seed=i)
            wr.write(f)
            per[i] = dets
        wr.release()
        if simulator_marker:
            # Như 'saferoad simulate': trình mô phỏng ký dấu mô phỏng cho video nguồn.
            write_marker(src, cfg(), synthetic=True)
        c = Config()
        c.video.source = str(src)
        c.video.write_overlay = True
        c.video.overlay_path = str(tmp_path / "overlay.mp4")
        c.privacy.enabled = privacy
        c.privacy.allow_unblurred_output = allow_unblurred
        c.privacy.motion_warmup = 2            # clip 8 frame: không che kín cả clip
        c.behavior.model_path = str(tmp_path / "none.joblib")
        res = Pipeline(c, detector=detector_factory(per), write_db=False).run(progress_every=0)
        return c, res

    def test_min_box_area_does_not_skip_blurring(self):
        import inspect

        from saferoad.pipeline import runner
        src = inspect.getsource(runner.Pipeline.run)
        assert "anonymizer.apply(frame, raw_detections)" in src
        assert src.index("raw_detections = detections") < src.index("min_area = cfg.detection")

    def test_overlay_forces_privacy_on_real_video(self, tmp_path):
        from saferoad.detection.detector import ReplayDetector
        c, res = self._run(tmp_path, ReplayDetector)
        assert c.privacy.enabled is True
        assert res.privacy and res.privacy["plates_blurred"] > 0
        assert is_anonymized(tmp_path / "overlay.mp4")

    def test_unblurred_flag_ignored_for_real_detector(self, tmp_path):
        # Hồi quy mục 6: cờ synthetic chỉ được tin khi detector là ReplayDetector.
        from saferoad.detection.detector import BaseDetector

        class FakeYolo(BaseDetector):
            def __init__(self, per):
                self.per = per

            def detect(self, frame, idx=0):
                return list(self.per.get(idx, []))

        c, _ = self._run(tmp_path, FakeYolo, allow_unblurred=True)
        assert c.privacy.enabled is True
        assert is_anonymized(tmp_path / "overlay.mp4")
        assert not is_synthetic(tmp_path / "overlay.mp4")

    def test_unblurred_flag_honoured_for_replay(self, tmp_path):
        from saferoad.detection.detector import ReplayDetector
        c, _ = self._run(tmp_path, ReplayDetector, allow_unblurred=True,
                         simulator_marker=True)
        assert c.privacy.enabled is False
        assert is_synthetic(tmp_path / "overlay.mp4")

    def test_replay_on_unmarked_source_is_anonymized(self, tmp_path):
        # F8: loại detector không còn quyết định "mô phỏng". ReplayDetector chạy trên
        # một video KHÔNG có dấu mô phỏng do trình mô phỏng ký => coi là video thật.
        from saferoad.detection.detector import ReplayDetector
        c, _ = self._run(tmp_path, ReplayDetector, allow_unblurred=True)
        assert c.privacy.enabled is True
        assert is_anonymized(tmp_path / "overlay.mp4")
        assert not is_synthetic(tmp_path / "overlay.mp4")

    def test_crash_mid_run_writes_no_marker(self, tmp_path, monkeypatch):
        from saferoad.detection.detector import ReplayDetector
        from saferoad.pipeline import overlay as ov

        real = ov.OverlayRenderer.draw
        calls = {"n": 0}

        def draw(self, *a, **k):
            calls["n"] += 1
            if calls["n"] == 4:
                raise MemoryError("hết RAM giữa chừng")
            return real(self, *a, **k)

        monkeypatch.setattr(ov.OverlayRenderer, "draw", draw)
        with pytest.raises(MemoryError):
            self._run(tmp_path, ReplayDetector, privacy=True)
        assert not marker_path(tmp_path / "overlay.mp4").exists()


class TestSecondary:
    """F3: bộ dò Haar rỗng (OpenCV 5.0 thiếu XML) không được báo 'có sẵn'."""

    def _empty_cascades(self, monkeypatch):
        class Empty:
            def __init__(self, *_a):
                pass

            def empty(self):
                return True

            def detectMultiScale(self, *_a, **_k):
                return []

        monkeypatch.setattr(cv2, "CascadeClassifier", Empty, raising=False)
        if not hasattr(cv2, "data"):
            class _D:
                haarcascades = "/nonexistent/"
            monkeypatch.setattr(cv2, "data", _D, raising=False)

    def test_empty_cascades_are_not_available(self, monkeypatch):
        from saferoad.privacy.anonymize import HaarSecondary
        self._empty_cascades(monkeypatch)
        h = HaarSecondary()
        assert not h.available and "rỗng" in h.reason

    def test_audit_with_empty_cascades_does_not_report_zero(self, tmp_path, monkeypatch):
        from saferoad.privacy.verify import audit_video_unlabeled
        vid = tmp_path / "v.mp4"
        w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        for _ in range(3):
            w.write(np.zeros((48, 64, 3), np.uint8))
        w.release()
        self._empty_cascades(monkeypatch)
        rep = audit_video_unlabeled(str(vid))
        assert rep["available"] is False and rep["suspect_regions"] is None

    def test_cli_audit_fails_closed_before_processing(self, tmp_path, monkeypatch, capsys):
        from saferoad import cli
        self._empty_cascades(monkeypatch)
        rc = cli.main(["anonymize", "--source", str(tmp_path / "khong-co.mp4"),
                       "--out", str(tmp_path / "o.mp4"), "--audit"])
        assert rc == 3
        assert not (tmp_path / "o.mp4").exists()
        assert "Không chạy được" in capsys.readouterr().err

    def test_haar_secondary_never_crashes(self):
        f, dets, _ = _scene()
        out = Anonymizer(cfg(secondary="haar")).apply(f, dets)
        assert out is not None and out.shape == f.shape

    def test_unlabeled_audit_reports_availability(self, tmp_path):
        from saferoad.privacy.verify import audit_video_unlabeled
        src = tmp_path / "a.mp4"
        TestVideoAndMarker()._video(src, 3)
        rep = audit_video_unlabeled(str(src), every=1)
        assert "available" in rep
        if rep["available"]:
            assert rep["frames_checked"] == 3
