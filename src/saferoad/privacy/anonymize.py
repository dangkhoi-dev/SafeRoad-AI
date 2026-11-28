"""Ẩn danh dữ liệu - che khuôn mặt và biển số VỪA KHÍT, an toàn cả khi detector hụt.

Tuân thủ Điều 5 Thể lệ cuộc thi và nguyên tắc bảo vệ dữ liệu cá nhân: video thu
tại nơi công cộng vẫn chứa thông tin nhận dạng (mặt người, biển số xe), nên phải
ẩn danh **trước khi** lưu trữ hoặc đưa vào hồ sơ dự thi.

Lịch sử
-------
* v2.0: chỉ che theo bbox detector ở đúng frame hiện tại => detector hụt là lộ.
* v2.1: thêm lề rộng, bám vết bằng cả bbox, dải che cố định, che toàn khung khi
  detector sụt/ảnh tối => hết lộ nhưng **che quá tay**: xe nhỏ hơn 64 px bị che cả
  xe, vùng bám vết phình to, cảnh tối hay lưu lượng giảm tự nhiên là che kín camera.
* v2.2 (bản này): che đúng vùng biển số/đầu người, và thay "che toàn khung" bằng
  **lớp chuyển động của camera cố định**.

Các tầng bảo vệ (v2.2)
----------------------
1. **Vùng theo bbox, vừa khít** - biển số: dải ``plate_band`` (45-98%) chiều cao,
   rộng ``plate_width`` (75%; xe 2 bánh 80%) bề ngang bbox; đầu người: ``face_ratio``
   (22%) trên của bbox, nhô lên trên mép bbox 10%; đầu người lái xe 2 bánh. Lề
   ``pad`` 8% + ``pad_px`` 7 px, cạnh tối thiểu ``min_region_px`` cho vật ở xa.
2. **Bám vết** - đối tượng vừa mất dấu vẫn được che **đúng vùng biển số/đầu** tại
   vị trí dự đoán: ``hold_frames`` (vật đang chạy), ``hold_static_frames`` (vật đứng
   yên - lớp chuyển động không thấy), ``hold_occluded_frames`` (vị trí dự đoán nằm
   trong bbox một vật khác đang được thấy: bị che khuất / NMS gộp). Lề nới dần, có trần.
3. **Chống rung bbox** (``track_union``) - vết đã ổn định mà bbox frame này lệch
   khỏi vị trí dự đoán thì che hợp của cả hai: bbox co/giật trong 1 frame không lộ.
4. **Lớp chuyển động** - camera giám sát giao thông đứng yên, nên trừ nền (MOG2)
   tìm được mọi vật đang chuyển động. Blob chuyển động KHÔNG được detection/bám vết
   nào giải thích là một đối tượng detector bỏ sót => che riêng blob đó. Lớp này thay
   cho che toàn khung khi detector lỗi, sụt detection, ảnh tối.
5. **Vùng cố định / bộ dò thứ hai** (tuỳ chọn) - đa giác theo hiện trường cho vật
   đứng yên mà detector hay hụt (bãi đỗ, cửa nhà); Haar mặt + biển số.
6. **Che toàn khung - phương án cuối** - chỉ khi detector lỗi VÀ lớp chuyển động
   chưa dùng được (chưa học xong nền, rung mạnh), hoặc độ sáng toàn cảnh đổi đột
   ngột (vài frame, trong lúc nền được học lại).

Cách che: khảm (pixelate) cỡ ô ≥ 8 px và ≈ 1/3 cạnh vùng, rồi mờ Gaussian - không
khôi phục được. Tracking/TTC chạy trên detection, không đọc ảnh đã che, nên việc
che không ảnh hưởng số liệu phân tích.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import PrivacyConfig
from ..types import Detection, VehicleClass

Box = tuple[int, int, int, int]
TWO_WHEEL = (VehicleClass.MOTORCYCLE, VehicleClass.BICYCLE)


# --------------------------------------------------------------------------- #
#  Phép che
# --------------------------------------------------------------------------- #
def _clip(box, w: int, h: int) -> Box | None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def _blur_region(
    frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, kernel: int
) -> None:
    """Làm mờ Gaussian một vùng chữ nhật, ngay trên ``frame`` (in-place)."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return

    roi = frame[y1:y2, x1:x2]
    # Kernel phải là số lẻ và không lớn hơn vùng cần làm mờ.
    k = min(kernel, (x2 - x1) // 2 * 2 - 1, (y2 - y1) // 2 * 2 - 1)
    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


def _pixelate_region(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                     min_block: int = 8) -> None:
    """Khảm + mờ: mỗi ô ``block``×``block`` chỉ còn một màu trung bình."""
    rw, rh = x2 - x1, y2 - y1
    if rw < 2 or rh < 2:
        return
    # Ô khảm tỉ lệ theo vùng (≈ 1/3 cạnh ngắn) nhưng không nhỏ hơn min_block:
    # ký tự biển số cao ~1/2 tấm biển nên mỗi ký tự còn ≤ 2 ô - không đọc được.
    block = max(min_block, min(rw, rh) // 3)
    small = cv2.resize(frame[y1:y2, x1:x2],
                       (max(1, rw // block), max(1, rh // block)),
                       interpolation=cv2.INTER_AREA)
    mosaic = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    k = max(3, (block // 2) * 2 + 1)
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(mosaic, (k, k), 0)


def _fill_region(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    roi = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = roi.reshape(-1, roi.shape[-1]).mean(axis=0).astype(frame.dtype)


def obscure(frame: np.ndarray, box, method: str = "pixelate", kernel: int = 31) -> bool:
    """Che một vùng theo ``method``. Trả về False nếu vùng nằm ngoài khung."""
    h, w = frame.shape[:2]
    c = _clip(box, w, h)
    if c is None:
        return False
    if method == "fill":
        _fill_region(frame, *c)
    elif method == "gaussian":
        # Kernel tỉ lệ theo vùng: kernel cố định 31 px trên tấm biển 200 px vẫn đọc được.
        rw, rh = c[2] - c[0], c[3] - c[1]
        _blur_region(frame, *c, max(kernel, (min(rw, rh) // 2) | 1))
    else:
        _pixelate_region(frame, *c)
    return True


def obscure_full_frame(frame: np.ndarray) -> np.ndarray:
    """Che toàn khung: khảm thô (ô ≈ 1/40 cạnh dài) - vẫn thấy luồng xe, không thấy ai."""
    h, w = frame.shape[:2]
    block = max(8, max(w, h) // 40)
    small = cv2.resize(frame, (max(1, w // block), max(1, h // block)),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _expand(box, frac: float, extra_px: float = 0.0) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    dx = (x2 - x1) * frac + extra_px
    dy = (y2 - y1) * frac + extra_px
    return (x1 - dx, y1 - dy, x2 + dx, y2 + dy)


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _inside_frac(a, b) -> float:
    """Tỉ lệ diện tích hộp ``a`` nằm trong hộp ``b``."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return iw * ih / area if area > 0 else 0.0


# --------------------------------------------------------------------------- #
#  Vùng nhạy cảm suy từ bbox
# --------------------------------------------------------------------------- #
def _pad(box, cfg: PrivacyConfig, extra_px: float = 0.0) -> tuple[float, float, float, float]:
    """Nới lề nhỏ, rồi bảo đảm cạnh tối thiểu ``min_region_px`` (giữ tâm)."""
    x1, y1, x2, y2 = _expand(box, cfg.pad, cfg.pad_px + extra_px)
    m = cfg.min_region_px
    if x2 - x1 < m:
        cx = (x1 + x2) / 2
        x1, x2 = cx - m / 2, cx + m / 2
    if y2 - y1 < m:
        cy = (y1 + y2) / 2
        y1, y2 = cy - m / 2, cy + m / 2
    return (x1, y1, x2, y2)


def raw_sensitive_regions(bbox, cls: VehicleClass,
                          cfg: PrivacyConfig) -> list[tuple[str, tuple]]:
    """Vùng biển số/đầu người trong một bbox, CHƯA nới lề."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return []
    cx = (x1 + x2) / 2
    out: list[tuple[str, tuple]] = []
    if cls is VehicleClass.PEDESTRIAN:
        if cfg.blur_faces:
            hw = w * 0.42
            # Đầu sát mép trên bbox: bbox rung xuống vài px là cắt mất trán/mắt, nên
            # vùng mặt vươn lên trên mép bbox thêm 10% chiều cao người.
            out.append(("face", (cx - hw, y1 - 0.10 * h, cx + hw, y1 + h * cfg.face_ratio)))
        return out
    two = cls in TWO_WHEEL
    if cfg.blur_plates:
        lo, hi = cfg.plate_band
        hw = w * (0.40 if two else cfg.plate_width / 2)
        top = y1 + h * (max(lo, 0.60) if two else lo)
        out.append(("plate", (cx - hw, top, cx + hw, y1 + h * hi)))
    if two and cfg.blur_faces:
        # Đầu người lái VÀ người ngồi sau: phần trên của bbox xe 2 bánh. v2.3 nới từ
        # 60% x 30% lên ``rider_band`` - xe chở 3 người, đầu người sau lệch ngang/thấp
        # hơn người lái (bản đánh giá: đầu người sau chỉ được che 36% và 75%).
        hw = w * cfg.rider_width / 2
        out.append(("face", (cx - hw, y1 - 0.08 * h, cx + hw, y1 + h * cfg.rider_band)))
    if (not two and cls is not VehicleClass.PEDESTRIAN and cfg.blur_faces and cfg.windshield
            and w >= cfg.windshield_min_px):
        # Mặt người lái sau kính chắn gió (v2.3, F4): chỉ với xe đủ lớn trong khung để
        # mặt sau kính có thể nhận ra (xe rộng >= windshield_min_px ⇒ mặt >= ~16 px).
        lo, hi = cfg.windshield_band
        hw = w * cfg.windshield_width / 2
        out.append(("face", (cx - hw, y1 + h * lo, cx + hw, y1 + h * hi)))
    return out


def sensitive_regions(det: Detection, cfg: PrivacyConfig) -> list[tuple[str, tuple]]:
    """Các vùng cần che của một detection (đã nới lề): ``[("face"|"plate", box)]``."""
    return [(k, _pad(b, cfg)) for k, b in raw_sensitive_regions(det.bbox, det.cls, cfg)]


# --------------------------------------------------------------------------- #
#  Bộ dò thứ hai (Haar) - độc lập với YOLO
# --------------------------------------------------------------------------- #
class HaarSecondary:
    """Haar cascade mặt + biển số đi kèm OpenCV (không cần tải gì thêm).

    Dùng được cho hai việc: (1) thêm vùng che khi YOLO hụt, (2) *kiểm toán* video
    đầu ra - nếu Haar còn tìm thấy mặt/biển số trên video đã che là có rò rỉ.
    """

    def __init__(self, scale: float = 0.5):
        self.scale = scale
        self.face = self.plate = None
        #: Vì sao không dùng được (rỗng nếu dùng được). Kiểm toán và CLI phải báo lỗi
        #: rõ ràng theo lý do này, KHÔNG được in "0 nghi vấn" (fail-open).
        self.reason = ""
        if not (hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")):
            self.reason = (f"OpenCV {cv2.__version__} không có CascadeClassifier "
                           "(OpenCV 5 đã chuyển Haar sang opencv-contrib)")
        else:
            base = cv2.data.haarcascades
            self.face = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
            self.plate = cv2.CascadeClassifier(base + "haarcascade_russian_plate_number.xml")
            empty = [n for n, c in (("mặt", self.face), ("biển số", self.plate)) if c.empty()]
            if empty:
                self.reason = (f"OpenCV {cv2.__version__}: cascade {', '.join(empty)} rỗng "
                               "(thiếu file XML trong cv2.data.haarcascades)")
        # Chỉ coi là dùng được khi CẢ HAI cascade đã nạp - một bộ dò rỗng mà vẫn báo
        # "có sẵn" thì kiểm toán sẽ luôn ra 0 nghi vấn trên video còn lộ.
        self.available = not self.reason
        if not self.available:
            import logging
            logging.getLogger(__name__).warning(
                "Bộ dò thứ hai/kiểm toán Haar KHÔNG dùng được: %s. Cài 'opencv-python<5' "
                "hoặc 'opencv-contrib-python'.", self.reason)
            self.face = self.plate = None

    def detect(self, frame: np.ndarray) -> list[tuple[str, tuple]]:
        if not self.available:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.scale != 1.0:
            gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale)
        s = 1.0 / self.scale
        out: list[tuple[str, tuple]] = []
        for kind, clf in (("face", self.face), ("plate", self.plate)):
            for (x, y, w, h) in clf.detectMultiScale(gray, 1.1, 4, minSize=(12, 12)):
                out.append((kind, (x * s, y * s, (x + w) * s, (y + h) * s)))
        return out


# --------------------------------------------------------------------------- #
#  Lớp chuyển động (camera cố định)
# --------------------------------------------------------------------------- #
class MotionLayer:
    """Trừ nền MOG2 ở độ phân giải thấp; trả về bbox các vật đang chuyển động.

    Chỉ dùng được với camera đứng yên (đúng với camera giám sát giao lộ). Khi tiền
    cảnh chiếm quá ``max_fg`` khung (camera rung, đổi cảnh, bật đèn), lớp này tự
    báo "không tin được" ở frame đó.
    """

    def __init__(self, cfg: PrivacyConfig):
        self.cfg = cfg
        # history dài (≈50 s @30fps): xe/người DỪNG chờ đèn đỏ vẫn còn là tiền cảnh
        # lâu, không bị nuốt vào nền sau vài giây => vẫn được che nếu detector hụt.
        self.bg = cv2.createBackgroundSubtractorMOG2(history=cfg.motion_history,
                                                     varThreshold=24, detectShadows=True)
        self.frames = 0
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.last_fg_frac = 0.0
        self.relearn = 0
        self.mean_lum: float | None = None
        #: Mức sáng tham chiếu (đi theo cảnh rất chậm) và hệ số nhân sáng frame vừa rồi.
        self.ref_lum: float | None = None
        self.gain = 1.0
        #: True ở frame có thay đổi độ sáng toàn cảnh đột ngột (tắt/bật đèn, mây che).
        self.light_change = False

    @property
    def ready(self) -> bool:
        return self.frames > self.cfg.motion_warmup

    def update(self, frame: np.ndarray) -> tuple[np.ndarray, float] | None:
        """``(mặt nạ tiền cảnh ở độ phân giải thấp, hệ số thu nhỏ)``; ``None`` nếu không tin được."""
        h, w = frame.shape[:2]
        s = min(1.0, self.cfg.motion_width / float(w))
        small = cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))),
                           interpolation=cv2.INTER_AREA) if s < 1.0 else frame
        # Học nhanh lúc đầu rồi chậm lại: nền ổn định nhưng vẫn theo kịp thay đổi ánh sáng.
        # Ngay sau một lần "cảnh đổi" (tắt/bật đèn, mây che) thì học lại thật nhanh để
        # lớp này hoạt động trở lại sau vài frame thay vì vài chục giây.
        if self.frames <= self.cfg.motion_warmup:
            rate = 0.1
        elif self.relearn > 0:
            rate = 0.35
            self.relearn -= 1
        else:
            rate = -1
        lum = float(small.mean())
        self.light_change = bool(self.mean_lum is not None and self.mean_lum > 1.0
                                 and abs(lum - self.mean_lum) / self.mean_lum > 0.25)
        self.mean_lum = lum if self.mean_lum is None else 0.8 * self.mean_lum + 0.2 * lum
        if self.light_change:
            self.mean_lum = lum
        # Cân bằng độ sáng (v2.3): cảnh tối đột ngột làm chênh lệch người/nền co lại
        # theo cùng tỉ lệ, dưới ngưỡng của MOG2 => người đi bộ detector bỏ sót không
        # còn là tiền cảnh. Nhân frame về mức sáng tham chiếu thì nền vẫn khớp mô hình
        # đã học và vật lạ lại nổi lên. Đổi sáng từ từ (chiều tối) => tham chiếu đi
        # theo, hệ số về 1.
        self.ref_lum = lum if self.ref_lum is None else (
            (1 - self.cfg.motion_ref_alpha) * self.ref_lum + self.cfg.motion_ref_alpha * lum)
        self.gain = 1.0
        if self.cfg.motion_normalize and self.ref_lum and lum > 0.5 and lum < 0.8 * self.ref_lum:
            self.gain = min(self.cfg.motion_max_gain, self.ref_lum / lum)
            small = cv2.convertScaleAbs(small, alpha=self.gain)
        fg = self.bg.apply(small, learningRate=rate)
        self.frames += 1
        fg = np.where(fg == 255, 255, 0).astype(np.uint8)      # bỏ bóng (127)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel)
        fg = cv2.dilate(fg, self.kernel, iterations=2)
        self.last_fg_frac = float(np.count_nonzero(fg)) / fg.size
        if not self.ready:
            return None
        if self.last_fg_frac > self.cfg.motion_max_fg:
            self.relearn = 4
            return None
        return fg, s

    def blobs(self, fg: np.ndarray, s: float, known=()) -> list[tuple[float, float, float, float]]:
        """Bbox (toạ độ gốc) các phần tiền cảnh KHÔNG nằm trong ``known`` (bbox đã biết).

        Trừ theo điểm ảnh chứ không theo blob: hai xe dính thành một blob mà cả hai
        đã được detector thấy thì không còn gì để che; chỉ phần chuyển động không
        giải thích được (vật bị bỏ sót) mới bị che.
        """
        rest = fg.copy()
        for b in known:
            x1, y1, x2, y2 = _expand(b, 0.10, 2)
            rest[max(0, int(y1 * s)):max(0, int(np.ceil(y2 * s))),
                 max(0, int(x1 * s)):max(0, int(np.ceil(x2 * s)))] = 0
        rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, self.kernel, iterations=1)
        n, _lab, st, _c = cv2.connectedComponentsWithStats(rest, connectivity=8)
        min_area = self.cfg.motion_min_area * fg.size
        out = []
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if area < min_area or min(bw, bh) < 2:
                continue
            out.append((x / s, y / s, (x + bw) / s, (y + bh) / s))
        return out


def _patch(gray: np.ndarray | None, box) -> np.ndarray | None:
    """Vùng ``box`` của ảnh xám, thu về 16×16, chuẩn hoá (để so tương quan)."""
    if gray is None:
        return None
    h, w = gray.shape[:2]
    c = _clip(box, w, h)
    if c is None or c[2] - c[0] < 4 or c[3] - c[1] < 4:
        return None
    p = cv2.resize(gray[c[1]:c[3], c[0]:c[2]], (16, 16), interpolation=cv2.INTER_AREA)
    p = p.astype(np.float32)
    p -= p.mean()
    n = float(np.linalg.norm(p))
    return p / n if n > 1e-3 else None


# --------------------------------------------------------------------------- #
#  Ẩn danh fail-safe
# --------------------------------------------------------------------------- #
@dataclass
class _Memory:
    bbox: tuple[float, float, float, float]
    cls: VehicleClass
    vel: tuple[float, float] = (0.0, 0.0)
    missed: int = 0
    hits: int = 1
    #: Vị trí dự đoán khi bbox mới lệch khỏi dự đoán (che hợp, chống rung bbox).
    jump: tuple | None = None
    #: Bbox ở lần THẤY gần nhất (giả thuyết "đã dừng lại" khi mất dấu - v2.3) và
    #: ảnh xám thu nhỏ của vùng đó (để biết vật còn đứng đó hay đã đi).
    seen: tuple | None = None
    patch: np.ndarray | None = None
    #: Tâm bbox ở các lần thấy gần nhất (frame, cx, cy) - ước lượng vận tốc bằng
    #: độ dời trên cả cửa sổ thay vì hiệu 2 frame (bbox rung ±4 px làm vận tốc nhiễu).
    hist: deque = None

    def observe(self, frame: int, bbox) -> None:
        self.seen = tuple(bbox)
        if self.hist is None:
            self.hist = deque(maxlen=10)
        self.hist.append((frame, (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2))
        if len(self.hist) >= 2:
            f0, x0, y0 = self.hist[0]
            f1, x1, y1 = self.hist[-1]
            dt = max(1, f1 - f0)
            self.vel = ((x1 - x0) / dt, (y1 - y0) / dt)


class Anonymizer:
    """Ẩn danh khung hình, an toàn khi detector hụt (xem docstring module).

    ``apply(frame, detections)``: ``detections=None`` nghĩa là detector **lỗi** ở
    frame này. Trả về khung đã che, hoặc ``None`` khi phải che toàn khung và
    ``fallback="drop"`` (người gọi KHÔNG được ghi frame đó ra đĩa).

    Thuộc tính đo mức che (để kiểm thử "che quá tay"): ``last_mask`` (ảnh nhị phân
    vùng đã che), ``last_area_frac``; thống kê tích luỹ trong ``stats``.
    """

    def __init__(self, cfg: PrivacyConfig):
        self.cfg = cfg
        self.faces_blurred = 0
        self.plates_blurred = 0
        self.held_regions = 0
        self.motion_regions = 0
        self.zone_regions = 0
        self.secondary_regions = 0
        self.fallback_frames = 0
        self.dropped_frames = 0
        self.dropout_events = 0
        self.detector_errors = 0
        self.frames = 0
        self.area_sum = 0.0
        self.fallback_reasons: dict[str, int] = {}
        self._memory: list[_Memory] = []
        #: Neo "vật đã dừng" (v2.3): [bbox thấy cuối, lớp, số frame] của vật đang chạy
        #: thì mất dấu. Giữ khi trừ nền vẫn thấy tiền cảnh ở đó (vật đứng yên vẫn khác
        #: nền), bỏ khi chỗ đó trống trở lại hoặc detector thấy lại vật.
        self._anchors: list[list] = []
        self._fg: tuple | None = None
        self._gray: np.ndarray | None = None
        self._counts: deque[int] = deque(maxlen=max(1, cfg.dropout_window))
        self._fallback_left = 0
        self._hold_light = False
        self._secondary = HaarSecondary() if cfg.secondary == "haar" else None
        self._motion = MotionLayer(cfg) if (cfg.motion and cfg.mode != "legacy") else None
        #: Vùng đã che ở frame gần nhất (để vẽ minh hoạ / kiểm thử).
        self.last_regions: list[tuple[str, Box]] = []
        self.last_fallback: str | None = None
        self.last_mask: np.ndarray | None = None
        self.last_area_frac = 0.0
        self.last_motion_ok = False

    # ------------------------------------------------------------------ #
    def _update_memory(self, detections: list[Detection]) -> None:
        """Ghép detection với bộ nhớ ngắn hạn theo IoU; mất dấu thì dự đoán tiếp."""
        cfg = self.cfg
        unmatched = set(range(len(self._memory)))
        fresh: list[_Memory] = []
        for det in detections:
            best, best_iou = None, 0.15
            for i in unmatched:
                m = self._memory[i]
                if (m.cls is VehicleClass.PEDESTRIAN) != (det.cls is VehicleClass.PEDESTRIAN):
                    continue
                v = _iou(m.bbox, det.bbox)
                if v > best_iou:
                    best, best_iou = i, v
            if best is None:
                m = _Memory(bbox=tuple(det.bbox), cls=det.cls)
                m.observe(self.frames, det.bbox)
                m.patch = _patch(self._gray, det.bbox) if cfg.stop_anchor else None
                fresh.append(m)
                continue
            unmatched.discard(best)
            m = self._memory[best]
            pred = (m.bbox[0] + m.vel[0], m.bbox[1] + m.vel[1],
                    m.bbox[2] + m.vel[0], m.bbox[3] + m.vel[1])
            dev = max(abs(p - q) for p, q in zip(pred, det.bbox))
            m.jump = pred if (cfg.track_union and m.hits >= 3 and dev > 2.0) else None
            m.observe(self.frames, det.bbox)
            if cfg.stop_anchor:
                m.patch = _patch(self._gray, det.bbox)
            m.bbox, m.cls, m.missed = tuple(det.bbox), det.cls, 0
            m.hits += 1
            fresh.append(m)
        for i in unmatched:
            m = self._memory[i]
            m.missed += 1
            if cfg.stop_anchor and m.missed == 1 and m.hits >= 2 and m.seen is not None:
                self._anchors.append([m.seen, m.cls, 0, m.patch])
            # Đối tượng ĐỨNG YÊN (chờ đèn đỏ, đỗ bên đường) được giữ lâu hơn: vị trí
            # không trôi nên vùng che không phình, mà lớp chuyển động lại không thấy nó.
            static = m.hits >= 3 and float(np.hypot(*m.vel)) < cfg.static_speed_px
            limit = cfg.hold_static_frames if static else cfg.hold_frames
            # Bị che khuất bởi một đối tượng đang được thấy (xe máy sát ô tô, NMS gộp
            # hai bbox): lớp chuyển động coi vùng đó là "đã biết" nên không bù được.
            if any(_inside_frac(m.bbox, d.bbox) >= 0.5 for d in detections):
                limit = max(limit, cfg.hold_occluded_frames)
            m.jump = None
            if m.missed > limit:
                continue
            # Vận tốc từ 1-2 lần thấy còn nhiễu: giảm mạnh để vùng dự đoán không trôi xa.
            if m.hits < 3:
                m.vel = (m.vel[0] * 0.5, m.vel[1] * 0.5)
            x1, y1, x2, y2 = m.bbox
            m.bbox = (x1 + m.vel[0], y1 + m.vel[1], x2 + m.vel[0], y2 + m.vel[1])
            fresh.append(m)
        self._memory = fresh
        self._update_anchors(detections)

    def _update_anchors(self, detections: list[Detection]) -> None:
        cfg = self.cfg
        keep = []
        for a in self._anchors:
            box, _cls, age, ref = a
            a[2] = age + 1
            if a[2] > cfg.stop_anchor_max_frames:
                continue
            if any(_iou(box, d.bbox) > 0.3 for d in detections):
                continue                       # detector thấy lại vật ở đúng chỗ đó
            # Vật còn đứng đó? (1) ảnh quanh đó vẫn khớp ảnh lúc thấy cuối (dò lệch ±12%
            # cạnh - vật thường còn trôi thêm một đoạn sau lần thấy cuối rồi mới dừng;
            # khớp ở đâu thì dời neo tới đó), hoặc (2) trừ nền vẫn thấy tiền cảnh.
            # Không còn dấu hiệu nào => vật đã đi, bỏ neo.
            cur, same = None, False
            if ref is not None and self._gray is not None:
                step = max(3.0, 0.12 * (box[2] - box[0]))
                best, best_box = -1.0, box
                for dx in (-step, 0.0, step):
                    for dy in (-step, 0.0, step):
                        b = (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)
                        c = _patch(self._gray, b)
                        if c is not None and float((ref * c).sum()) > best:
                            best, best_box, cur = float((ref * c).sum()), b, c
                same = best >= cfg.stop_anchor_ncc
                if same:
                    a[0] = box = best_box
            moving_fg = False
            if self._fg is not None:
                fg, s = self._fg
                x1, y1, x2, y2 = (int(max(0, v * s)) for v in box)
                fgp = fg[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
                moving_fg = bool(fgp.size) and float(np.count_nonzero(fgp)) / fgp.size >= cfg.stop_anchor_fg
            # Không có ảnh mẫu (vùng phẳng) và không có lớp chuyển động: giữ có hạn.
            blind = (ref is None or cur is None) and self._fg is None
            if not (same or moving_fg or (blind and a[2] <= cfg.hold_static_frames)):
                continue
            keep.append(a)
        self._anchors = keep[-200:]

    def _held_regions(self) -> list[tuple[str, tuple]]:
        cfg = self.cfg
        out = []
        for m in self._memory:
            if m.missed == 0:
                continue
            speed = float(np.hypot(*m.vel))
            for _kind, b in raw_sensitive_regions(m.bbox, m.cls, cfg):
                side = min(b[2] - b[0], b[3] - b[1])
                # Bất định tăng theo số frame mất dấu và theo tốc độ (dự đoán xa hơn).
                grow = (cfg.hold_growth_px + 0.5 * speed) * m.missed
                grow = min(grow, cfg.hold_growth_cap * max(side, 6))
                out.append(("held", _pad(b, cfg, grow)))
        for box, cls, _age, _ref in self._anchors:
            out.extend(("held", _pad(b, cfg, cfg.hold_growth_px))
                       for _k, b in raw_sensitive_regions(box, cls, cfg))
        return out

    def regions(self, frame: np.ndarray, detections: list[Detection]) -> list[tuple[str, tuple]]:
        """Vùng che theo detection + bám vết (+ vùng tuỳ chọn). Không gồm lớp chuyển động."""
        cfg = self.cfg
        out: list[tuple[str, tuple]] = []
        if cfg.mode == "legacy":
            for det in detections:
                out.extend(_legacy_regions(det, cfg))
            return out
        self._update_memory(detections)
        for m in self._memory:
            if m.missed == 0:
                out.extend(sensitive_regions(Detection(m.bbox, 1.0, m.cls), cfg))
                if m.jump is not None:
                    out.extend(("held", b) for _k, b in
                               sensitive_regions(Detection(m.jump, 1.0, m.cls), cfg))
        out.extend(self._held_regions())
        h, w = frame.shape[:2]
        if cfg.far_field_y > 0:
            out.append(("zone", (0, 0, w, h * cfg.far_field_y)))
        if cfg.edge_band > 0:
            eb = w * cfg.edge_band
            out.append(("zone", (0, 0, eb, h)))
            out.append(("zone", (w - eb, 0, w, h)))
        if self._secondary is not None:
            for _kind, box in self._secondary.detect(frame):
                out.append(("secondary", _pad(box, cfg, 2)))
        return out

    def _absorbed(self, m: _Memory, fg: np.ndarray, s: float) -> bool:
        """Vật đứng yên đã bị nền "nuốt" (ít tiền cảnh trong bbox của nó).

        Khi đó tiền cảnh bên trong bbox KHÔNG phải của nó - người đi ngang trước một
        xe buýt đang đỗ (F5). Không trừ bbox đó khỏi lớp chuyển động nữa.
        """
        if m.hits < 3 or float(np.hypot(*m.vel)) >= self.cfg.static_speed_px:
            return False
        x1, y1, x2, y2 = (int(max(0, v * s)) for v in m.bbox)
        patch = fg[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
        return bool(patch.size) and float(np.count_nonzero(patch)) / patch.size < self.cfg.absorbed_fg

    def _motion_regions(self, motion) -> list[tuple[str, tuple]]:
        """Phần chuyển động không detection/bám vết nào giải thích => vật bị bỏ sót."""
        fg, s = motion
        # Chỉ trừ chuyển động của vật detector THẤY ở frame này. Hộp bám vết (đang
        # mất dấu) chỉ là dự đoán: trừ theo nó thì phần vật trượt ra ngoài dự đoán
        # vừa không bị che bởi hộp giữ, vừa bị lớp chuyển động bỏ qua (v2.3).
        known = [m.bbox for m in self._memory if m.missed == 0 and not self._absorbed(m, fg, s)]
        pad, pad_px = self.cfg.motion_pad, self.cfg.motion_pad_px
        return [("motion", _expand(b, pad, pad_px)) for b in self._motion.blobs(fg, s, known)]

    # ------------------------------------------------------------------ #
    def _account(self, out: np.ndarray, kind: str, box) -> None:
        c = _clip(box, out.shape[1], out.shape[0])
        if c is None:
            return
        self.last_regions.append((kind, c))
        self.last_mask[c[1]:c[3], c[0]:c[2]] = 1
        if kind == "face":
            self.faces_blurred += 1
        elif kind == "plate":
            self.plates_blurred += 1
        elif kind == "held":
            self.held_regions += 1
        elif kind == "motion":
            self.motion_regions += 1
        elif kind == "secondary":
            self.secondary_regions += 1
        else:
            self.zone_regions += 1

    def _full_frame(self, frame: np.ndarray, reason: str) -> np.ndarray | None:
        self.fallback_frames += 1
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
        self.last_fallback = reason
        self.last_mask[:] = 1
        self.last_area_frac = 1.0
        self.area_sum += 1.0
        if self.cfg.fallback == "drop":
            self.dropped_frames += 1
            return None
        return obscure_full_frame(frame)

    def apply(self, frame: np.ndarray, detections: list[Detection] | None) -> np.ndarray | None:
        """Trả về khung hình đã ẩn danh. Không sửa ``frame`` gốc."""
        if not self.cfg.enabled:
            return frame
        cfg = self.cfg
        self.frames += 1
        self.last_regions = []
        self.last_fallback = None
        self.last_mask = np.zeros(frame.shape[:2], np.uint8)
        failed = detections is None
        dets = list(detections or [])
        if failed:
            self.detector_errors += 1

        # Lớp chuyển động luôn cập nhật nền (kể cả frame lỗi) để sẵn sàng khi cần.
        motion = self._motion.update(frame) if self._motion is not None else None
        self.last_motion_ok = motion is not None

        if cfg.mode != "legacy":
            # Sụt detection đột ngột: chỉ ghi nhận - bám vết + lớp chuyển động lo.
            if len(self._counts) >= max(3, cfg.dropout_window // 3) and not failed:
                prev = float(np.mean(self._counts))
                if prev >= cfg.dropout_min_prev and len(dets) < cfg.dropout_ratio * prev:
                    self.dropout_events += 1
            if not failed:
                self._counts.append(len(dets))

            # Phương án cuối: che toàn khung khi không còn lớp nào dùng được.
            reason = None
            if cfg.fallback != "none":
                if failed and motion is None:
                    reason = "detector_error_no_motion"
                elif (cfg.warmup_fallback and self._motion is not None
                      and not self._motion.ready):
                    reason = "motion_warmup"
                elif (cfg.light_change_fallback and self._motion is not None
                      and self._motion.ready and self._motion.light_change):
                    # Độ sáng toàn cảnh đổi đột ngột: lớp chuyển động mất tác dụng vài
                    # frame và detector cũng hay hụt đúng lúc này => che kín ngắn hạn
                    # (fallback_hold frame) trong lúc nền được học lại.
                    reason = "light_change"
                elif cfg.min_brightness > 0:
                    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
                    if float(small.mean()) < cfg.min_brightness:
                        reason = "too_dark"
                if reason is not None:
                    self._fallback_left = max(0, cfg.fallback_hold)
                    self._hold_light = reason == "light_change"
                elif self._fallback_left > 0 and (motion is None or self._hold_light):
                    # Sau đổi sáng, nền vừa học lại bằng tốc độ cao có thể đã "nuốt" cả
                    # vật đang đứng => giữ che kín đủ fallback_hold frame.
                    self._fallback_left -= 1
                    reason = "fallback_hold"
                else:
                    self._fallback_left = 0
            if reason is not None:
                if dets:
                    self._update_memory(dets)
                return self._full_frame(frame, reason)

        out = frame.copy()
        self._fg = motion
        self._gray = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame) \
            if cfg.stop_anchor else None
        for kind, box in self.regions(frame, dets):
            if obscure(out, box, cfg.method, cfg.blur_kernel):
                self._account(out, kind, box)
        if motion is not None and cfg.mode != "legacy":
            for kind, box in self._motion_regions(motion):
                if obscure(out, box, cfg.method, cfg.blur_kernel):
                    self._account(out, kind, box)
        for poly in cfg.zones:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
            if len(pts) < 3:
                continue
            x, y, bw, bh = cv2.boundingRect(pts)
            masked = out.copy()
            obscure(masked, (x, y, x + bw, y + bh), cfg.method, cfg.blur_kernel)
            mask = np.zeros(out.shape[:2], np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            out[mask > 0] = masked[mask > 0]
            self.last_mask[mask > 0] = 1
            self.zone_regions += 1
            self.last_regions.append(("zone", (x, y, x + bw, y + bh)))
        self.last_area_frac = float(self.last_mask.mean())
        self.area_sum += self.last_area_frac
        return out

    @property
    def stats(self) -> dict:
        return {
            "frames": self.frames,
            "faces_blurred": self.faces_blurred,
            "plates_blurred": self.plates_blurred,
            "held_regions": self.held_regions,
            "motion_regions": self.motion_regions,
            "zone_regions": self.zone_regions,
            "secondary_regions": self.secondary_regions,
            "detector_errors": self.detector_errors,
            "dropout_events": self.dropout_events,
            "fallback_frames": self.fallback_frames,
            "dropped_frames": self.dropped_frames,
            "fallback_reasons": dict(self.fallback_reasons),
            "mean_blurred_area": round(self.area_sum / self.frames, 4) if self.frames else 0.0,
        }


def _legacy_regions(det: Detection, cfg: PrivacyConfig) -> list[tuple[str, tuple]]:
    """Vùng che của bản v2.0 (chỉ để so sánh) - không lề, không bám vết."""
    x1, y1, x2, y2 = det.bbox
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 4:
        return []
    if det.cls is VehicleClass.PEDESTRIAN:
        if not cfg.blur_faces:
            return []
        return [("face", (x1 + w * 0.15, y1, x2 - w * 0.15, y1 + h * cfg.face_ratio))]
    out = []
    if cfg.blur_plates:
        lo, hi = cfg.plate_band
        out.append(("plate", (x1 + w * 0.22, y1 + h * lo, x2 - w * 0.22, y1 + h * hi)))
    if det.cls in TWO_WHEEL and cfg.blur_faces:
        out.append(("face", (x1 + w * 0.25, y1, x2 - w * 0.25, y1 + h * 0.30)))
    return out


def anonymize_video(
    src_path: str,
    dst_path: str,
    detector,
    cfg: PrivacyConfig,
    progress_every: int = 300,
) -> dict:
    """Chạy ẩn danh trên toàn bộ một video và ghi ra file mới.

    Đây là bước tiền xử lý bắt buộc cho mọi video tự quay trước khi đưa vào hồ sơ.
    Detector ném lỗi ở frame nào thì frame đó được che bằng lớp chuyển động (hoặc
    che toàn khung nếu lớp này chưa sẵn sàng) - không dừng giữa chừng, không ghi
    frame chưa che. Dấu ẩn danh chỉ được ghi khi đã xử lý hết video.
    """
    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {src_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Ghi ra file tạm, chỉ đổi tên + ghi dấu khi chạy HẾT video: dừng giữa chừng
    # (lỗi đọc, Ctrl+C) thì không bao giờ có file "đã ẩn danh" dở dang.
    dst = Path(dst_path)
    part = dst.with_name(dst.stem + ".part" + dst.suffix)
    marker_path(dst).unlink(missing_ok=True)
    writer = cv2.VideoWriter(str(part), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    anon = Anonymizer(cfg)
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            try:
                dets = detector.detect(frame, idx)
            except Exception:  # noqa: BLE001 - lỗi gì cũng phải che toàn khung
                dets = None
            out = anon.apply(frame, dets)
            if out is not None:
                writer.write(out)
            idx += 1
            if progress_every and idx % progress_every == 0:
                print(f"  ẩn danh {idx} frames...", flush=True)
    except BaseException:
        cap.release()
        writer.release()
        part.unlink(missing_ok=True)
        raise
    cap.release()
    writer.release()
    part.replace(dst)

    stats = anon.stats
    stats["frames"] = idx
    write_marker(dst, cfg, stats)
    return stats


# --------------------------------------------------------------------------- #
#  Dấu "đã ẩn danh" cạnh file video - dashboard chỉ phát video có dấu HỢP LỆ
#  (có chữ ký của khoá tin cậy, SHA khớp file). Chi tiết: privacy/marker.py
# --------------------------------------------------------------------------- #
from .marker import marker_path, marker_status, cached_status  # noqa: E402
from .marker import sha256_file as _sha256_file  # noqa: E402,F401


def write_marker(video: str | Path, cfg: PrivacyConfig, stats: dict | None = None,
                 synthetic: bool = False, source: str | None = None) -> Path:
    """Ghi ``<video>.privacy.json`` có chữ ký: cấu hình che + thống kê + SHA-256.

    SHA-256 ràng dấu với đúng file đó; chữ ký ràng dấu với khoá của nhóm (hoặc khoá
    tạm của máy chủ demo). ``synthetic=True`` chỉ được gọi bởi trình mô phỏng hoặc
    khi video NGUỒN đã có dấu mô phỏng hợp lệ (xem runner.py).
    """
    import logging

    from .marker import build_meta, key_file, write_marker_meta

    kind = "synthetic" if synthetic else "anonymized"
    meta = build_meta(video, kind, source or ("simulator" if synthetic else "anonymizer"), {
        "mode": cfg.mode, "method": cfg.method, "fallback": cfg.fallback,
        "hold_frames": cfg.hold_frames, "secondary": cfg.secondary,
        "stats": stats or {},
    })
    if not meta.get("sig"):
        logging.getLogger(__name__).warning(
            "Chưa có khoá ký dấu (%s): dấu của %s chưa ký nên dashboard sẽ không phát. "
            "Chạy 'saferoad marker init' rồi 'saferoad marker sign'.", key_file(), Path(video).name)
    return write_marker_meta(video, meta)


def is_anonymized(video: str | Path) -> bool:
    st = cached_status(video)
    return st.ok and st.kind == "anonymized"


def is_servable(video: str | Path) -> bool:
    """Được phép phát: dấu đã ẩn danh hoặc mô phỏng, có chữ ký hợp lệ, SHA khớp."""
    return cached_status(video).ok


def is_synthetic(video: str | Path) -> bool:
    """Video mô phỏng có dấu hợp lệ do trình mô phỏng ký (không có người/biển số thật)."""
    st = cached_status(video)
    return st.ok and st.kind == "synthetic"
