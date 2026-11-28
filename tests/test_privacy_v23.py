"""v2.3: các ca bản đánh giá v2.2 chỉ ra (F4, F5, F6, dừng khi mất dấu)."""

from __future__ import annotations

import cv2
import numpy as np

from saferoad.config import PrivacyConfig
from saferoad.privacy.anonymize import Anonymizer, raw_sensitive_regions, sensitive_regions
from saferoad.privacy.verify import is_leak
from saferoad.types import Detection, VehicleClass

W, H = 640, 360


def _bg():
    rng = np.random.default_rng(7)
    return (np.full((H, W, 3), 105, np.uint8) + rng.integers(0, 6, (H, W, 3), dtype=np.uint8))


def _face(f, box, seed):
    x1, y1, x2, y2 = (int(v) for v in box)
    f[y1:y2, x1:x2] = np.random.default_rng(seed).integers(0, 255, (y2 - y1, x2 - x1, 3),
                                                           dtype=np.uint8)


def _covered(regions, box) -> float:
    m = np.zeros((H + 100, W + 100), np.uint8)
    for _k, (a, b, c, d) in regions:
        m[max(0, int(b)):max(0, int(np.ceil(d))), max(0, int(a)):max(0, int(np.ceil(c)))] = 1
    x1, y1, x2, y2 = box
    return float(m[y1:y2, x1:x2].mean())


def cfg(**kw):
    return PrivacyConfig(enabled=True, **kw)


class TestF4Regions:
    def test_three_riders_heads_covered(self):
        # Xe máy chở 3: đầu người lái giữa, hai người sau lệch trái/phải và thấp hơn.
        bike = (190, 100, 300, 230)                      # rộng 110, cao 130
        heads = [(236, 100, 254, 118), (192, 112, 210, 130), (282, 118, 300, 136)]
        regs = sensitive_regions(Detection(bike, 0.9, VehicleClass.MOTORCYCLE), cfg())
        for h in heads:
            assert _covered(regs, h) >= 0.99, h
        old = sensitive_regions(Detection(bike, 0.9, VehicleClass.MOTORCYCLE),
                                cfg(rider_width=0.60, rider_band=0.30))
        assert min(_covered(old, h) for h in heads) < 0.9     # v2.2 hở người ngồi sau

    def test_near_car_windshield_covered(self):
        car = (100, 80, 300, 260)                        # rộng 200 px: gần camera
        driver = (210, 120, 236, 150)                    # mặt sau kính, phía trên giữa xe
        regs = sensitive_regions(Detection(car, 0.9, VehicleClass.CAR), cfg())
        assert _covered(regs, driver) >= 0.99
        no = sensitive_regions(Detection(car, 0.9, VehicleClass.CAR), cfg(windshield=False))
        assert _covered(no, driver) < 0.5

    def test_far_car_no_windshield_mask(self):
        # Xe nhỏ ở xa: mặt sau kính < 16 px, không nhận ra được => không che (đỡ che quá tay).
        regs = raw_sensitive_regions((100, 100, 180, 160), VehicleClass.CAR, cfg())
        assert [k for k, _ in regs] == ["plate"]


class TestF5PersonInsideStationaryBus:
    def test_walker_in_front_of_parked_bus_masked(self):
        bus_box = (150, 60, 470, 300)
        bg = _bg()
        cv2.rectangle(bg, bus_box[:2], bus_box[2:], (40, 140, 200), -1)   # xe buýt đỗ sẵn
        anon = Anonymizer(cfg(windshield=False))
        bus = Detection(bus_box, 0.9, VehicleClass.TRUCK)
        for _ in range(40):                              # học nền có xe buýt đứng yên
            anon.apply(bg.copy(), [bus])
        leaks = 0
        for i in range(30):
            f = bg.copy()
            x = 200 + 5 * i
            cv2.rectangle(f, (x, 140), (x + 30, 280), (90, 60, 160), -1)
            face = (x + 7, 144, x + 23, 164)
            _face(f, face, i)
            out = anon.apply(f, [bus])                   # detector chỉ thấy xe buýt
            leaks += int(is_leak(f, out, face))
        assert leaks == 0


class TestStoppedWhileMissed:
    def test_object_that_stops_while_undetected_stays_covered(self):
        # Xe máy đang chạy, detector mất dấu đúng lúc nó dừng (đèn đỏ) và không thấy
        # lại suốt 4 s: vùng dự đoán trôi đi, trừ nền nuốt xe sau vài giây đứng yên.
        bg = _bg()
        anon = Anonymizer(cfg())
        for _ in range(30):
            anon.apply(bg.copy(), [])
        leaks = 0
        for i in range(150):
            x = 100 + 6 * min(i, 8)                      # chạy 8 frame rồi đứng yên
            f = bg.copy()
            box = (x, 150, x + 60, 260)
            cv2.rectangle(f, box[:2], box[2:], (60, 90, 150), -1)
            face = (x + 21, 152, x + 39, 170)
            _face(f, face, 99)
            dets = [Detection(box, 0.9, VehicleClass.MOTORCYCLE)] if i < 8 else []
            out = anon.apply(f, dets)
            leaks += int(is_leak(f, out, face))
        assert leaks == 0

    def test_anchor_released_when_place_empties(self):
        bg = _bg()
        anon = Anonymizer(cfg())
        for _ in range(30):
            anon.apply(bg.copy(), [])
        for i in range(8):
            f = bg.copy()
            box = (100 + 6 * i, 150, 160 + 6 * i, 260)
            cv2.rectangle(f, box[:2], box[2:], (60, 90, 150), -1)
            anon.apply(f, [Detection(box, 0.9, VehicleClass.MOTORCYCLE)])
        for _ in range(40):                              # xe đi khỏi khung: chỗ đó trống
            anon.apply(bg.copy(), [])
        assert anon._anchors == []
