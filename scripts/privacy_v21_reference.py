"""BẢN THAM CHIẾU v2.1 - CHỈ dùng trong scripts/make_privacy_demo.py để so sánh.

Đây là bộ ẩn danh v2.1 nguyên trạng (vùng che rộng, che toàn khung khi detector
sụt/ảnh tối). Mã đang dùng thật nằm ở src/saferoad/privacy/anonymize.py (v2.2).

Ẩn danh dữ liệu - làm mờ khuôn mặt và biển số, an toàn cả khi detector hụt.

Tuân thủ Điều 5 Thể lệ cuộc thi và nguyên tắc bảo vệ dữ liệu cá nhân: video thu
tại nơi công cộng vẫn chứa thông tin nhận dạng (mặt người, biển số xe), nên phải
ẩn danh **trước khi** lưu trữ hoặc đưa vào hồ sơ dự thi.

Vấn đề của cách cũ
------------------
Bản v2.0 chỉ làm mờ theo bbox của detector **ở đúng frame hiện tại**. Mỗi khi
detector hụt (che khuất, xe nhỏ ở xa, ánh sáng kém, bbox lệch) là biển số/khuôn
mặt lộ nguyên vẹn trong frame đó. Ở 30 FPS, chỉ một frame lộ là đủ để chụp lại.

Nguyên tắc mới: *fail-safe* (hỏng thì che nhiều hơn, không bao giờ che ít hơn)
--------------------------------------------------------------------------
Năm lớp bảo vệ chồng lên nhau, lớp sau đỡ cho lớp trước:

1. **Vùng theo bbox, có lề** - mặt (phần trên bbox người / người ngồi xe máy),
   biển số (dải dưới thân xe), nới thêm ``pad``. Bbox nhỏ hơn ``small_box_px``
   thì che cả bbox vì không đủ chi tiết để định vị chính xác.
2. **Bám vết theo thời gian** - đối tượng vừa mất dấu vẫn được che thêm
   ``hold_frames`` frame tại vị trí dự đoán (vận tốc không đổi), lề tăng dần.
   Đây là lớp bịt lỗ hổng lớn nhất: detector hụt ngắt quãng vài frame.
3. **Vùng cố định** - đa giác luôn che (vỉa hè, cửa nhà) và dải xa ``far_field_y``.
4. **Bộ dò thứ hai độc lập** (tuỳ chọn) - Haar cascade mặt + biển số có sẵn
   trong OpenCV, không cần tải model. Hai detector khác bản chất ít khi cùng hụt.
5. **Fallback toàn khung** - detector báo lỗi, số đối tượng sụt bất thường so
   với các frame trước, hoặc ảnh quá tối: che **toàn bộ** khung (hoặc bỏ frame).

Làm mờ không khôi phục được: mặc định khảm (pixelate) với cỡ ô tỉ lệ theo vùng,
sau đó mờ Gaussian - Gaussian kernel cố định trên vùng lớn có thể bị khử mờ một
phần, còn khảm thì mất hẳn thông tin trong mỗi ô.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from saferoad.config import PrivacyConfig
from saferoad.types import Detection, VehicleClass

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


# --------------------------------------------------------------------------- #
#  Vùng nhạy cảm suy từ bbox
# --------------------------------------------------------------------------- #
def sensitive_regions(det: Detection, cfg: PrivacyConfig) -> list[tuple[str, tuple]]:
    """Các vùng cần che của một detection: ``[("face"|"plate"|"body", box), ...]``."""
    x1, y1, x2, y2 = det.bbox
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return []
    kind = "face" if det.cls is VehicleClass.PEDESTRIAN else "plate"
    # Quá nhỏ để định vị biển số/mặt: che cả bbox (thà che dư).
    if h < cfg.small_box_px or w < cfg.small_box_px * 0.4:
        if (kind == "face" and cfg.blur_faces) or (kind == "plate" and cfg.blur_plates):
            return [(kind, _expand(det.bbox, cfg.pad))]
        return []

    out: list[tuple[str, tuple]] = []
    if det.cls is VehicleClass.PEDESTRIAN:
        if cfg.blur_faces:
            face = (x1 + w * 0.10, y1, x2 - w * 0.10, y1 + h * cfg.face_ratio)
            out.append(("face", _expand(face, cfg.pad)))
        return out

    if cfg.blur_plates:
        lo, hi = cfg.plate_band
        # Biển số có thể ở đầu HOẶC đuôi xe và lệch tâm khi xe chéo góc: lấy
        # gần hết bề ngang dải dưới thay vì 56% ở giữa như bản cũ.
        plate = (x1 + w * 0.08, y1 + h * lo, x2 - w * 0.08, y1 + h * hi)
        out.append(("plate", _expand(plate, cfg.pad)))
    if det.cls in TWO_WHEEL and cfg.blur_faces:
        rider = (x1 + w * 0.15, y1, x2 - w * 0.15, y1 + h * 0.40)
        out.append(("face", _expand(rider, cfg.pad)))
    return out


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
        # OpenCV 5 chuyển Haar sang opencv-contrib: không có thì báo rõ, không âm thầm bỏ qua.
        self.available = hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")
        if not self.available:
            import logging
            logging.getLogger(__name__).warning(
                "OpenCV %s không có CascadeClassifier - bộ dò thứ hai/kiểm toán Haar bị tắt. "
                "Cài 'opencv-python<5' hoặc 'opencv-contrib-python' để bật.", cv2.__version__)
            self.face = self.plate = None
            return
        base = cv2.data.haarcascades
        self.face = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        self.plate = cv2.CascadeClassifier(base + "haarcascade_russian_plate_number.xml")

    def detect(self, frame: np.ndarray) -> list[tuple[str, tuple]]:
        if not self.available:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.scale != 1.0:
            gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale)
        s = 1.0 / self.scale
        out: list[tuple[str, tuple]] = []
        for kind, clf in (("face", self.face), ("plate", self.plate)):
            if clf.empty():
                continue
            for (x, y, w, h) in clf.detectMultiScale(gray, 1.1, 4, minSize=(12, 12)):
                out.append((kind, (x * s, y * s, (x + w) * s, (y + h) * s)))
        return out


# --------------------------------------------------------------------------- #
#  Ẩn danh fail-safe
# --------------------------------------------------------------------------- #
@dataclass
class _Memory:
    bbox: tuple[float, float, float, float]
    cls: VehicleClass
    vel: tuple[float, float] = (0.0, 0.0)
    missed: int = 0
    #: Bbox ở lần cuối detector thấy - vùng che khi mất dấu là HỢP của vị trí này
    #: và vị trí dự đoán, để không phụ thuộc hoàn toàn vào vận tốc ước lượng nhiễu.
    last_seen: tuple[float, float, float, float] | None = None


class Anonymizer:
    """Ẩn danh khung hình, an toàn khi detector hụt (xem docstring module).

    ``apply(frame, detections)``: ``detections=None`` nghĩa là detector **lỗi** ở
    frame này - khung sẽ bị che toàn bộ. Trả về khung đã che, hoặc ``None`` khi
    ``fallback="drop"`` (người gọi KHÔNG được ghi frame đó ra đĩa).
    """

    def __init__(self, cfg: PrivacyConfig):
        self.cfg = cfg
        self.faces_blurred = 0
        self.plates_blurred = 0
        self.held_regions = 0
        self.zone_regions = 0
        self.secondary_regions = 0
        self.fallback_frames = 0
        self.dropped_frames = 0
        self.frames = 0
        self.fallback_reasons: dict[str, int] = {}
        self._memory: list[_Memory] = []
        self._counts: deque[int] = deque(maxlen=max(1, cfg.dropout_window))
        self._fallback_left = 0
        self._secondary = HaarSecondary() if cfg.secondary == "haar" else None
        #: Vùng đã che ở frame gần nhất (để vẽ minh hoạ / kiểm thử).
        self.last_regions: list[tuple[str, Box]] = []
        self.last_fallback: str | None = None

    # ------------------------------------------------------------------ #
    def _check_fallback(self, frame: np.ndarray, detections) -> str | None:
        cfg = self.cfg
        if cfg.fallback == "none":
            return None
        if detections is None:
            return "detector_error"
        n = len(detections)
        if len(self._counts) >= max(3, cfg.dropout_window // 3):
            prev = float(np.mean(self._counts))
            if prev >= cfg.dropout_min_prev and n < cfg.dropout_ratio * prev:
                return "detection_dropout"
        if cfg.min_brightness > 0:
            small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            if float(small.mean()) < cfg.min_brightness:
                return "too_dark"
        return None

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
                fresh.append(_Memory(bbox=tuple(det.bbox), cls=det.cls,
                                     last_seen=tuple(det.bbox)))
                continue
            unmatched.discard(best)
            m = self._memory[best]
            ocx, ocy = (m.bbox[0] + m.bbox[2]) / 2, (m.bbox[1] + m.bbox[3]) / 2
            ncx, ncy = (det.bbox[0] + det.bbox[2]) / 2, (det.bbox[1] + det.bbox[3]) / 2
            step = max(1, m.missed + 1)
            vx, vy = (ncx - ocx) / step, (ncy - ocy) / step
            m.vel = (0.6 * vx + 0.4 * m.vel[0], 0.6 * vy + 0.4 * m.vel[1])
            m.bbox, m.cls, m.missed = tuple(det.bbox), det.cls, 0
            m.last_seen = tuple(det.bbox)
            fresh.append(m)
        for i in unmatched:
            m = self._memory[i]
            m.missed += 1
            if m.missed > cfg.hold_frames:
                continue
            vx, vy = m.vel
            x1, y1, x2, y2 = m.bbox
            m.bbox = (x1 + vx, y1 + vy, x2 + vx, y2 + vy)
            fresh.append(m)
        self._memory = fresh

    def regions(self, frame: np.ndarray, detections: list[Detection]) -> list[tuple[str, tuple]]:
        """Toàn bộ vùng sẽ che ở frame này (chưa cắt theo khung)."""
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
            else:
                # Mất dấu: không biết chắc biển số/mặt ở đâu trong bbox dự đoán
                # => che cả bbox, lề tăng theo số frame đã mất dấu.
                kind = "held"
                if (m.cls is VehicleClass.PEDESTRIAN and not cfg.blur_faces) or (
                        m.cls is not VehicleClass.PEDESTRIAN and not cfg.blur_plates):
                    continue
                ls = m.last_seen or m.bbox
                hull = (min(ls[0], m.bbox[0]), min(ls[1], m.bbox[1]),
                        max(ls[2], m.bbox[2]), max(ls[3], m.bbox[3]))
                out.append((kind, _expand(hull, cfg.pad + cfg.hold_growth * m.missed)))

        h, w = frame.shape[:2]
        if cfg.far_field_y > 0:
            out.append(("zone", (0, 0, w, h * cfg.far_field_y)))
        if cfg.edge_band > 0:
            # Đối tượng mới đi vào từ mép khung thường chưa được detector bắt kịp.
            eb = w * cfg.edge_band
            out.append(("zone", (0, 0, eb, h)))
            out.append(("zone", (w - eb, 0, w, h)))
        if self._secondary is not None:
            for kind, box in self._secondary.detect(frame):
                out.append(("secondary", _expand(box, max(cfg.pad, 0.25))))
        return out

    # ------------------------------------------------------------------ #
    def apply(self, frame: np.ndarray, detections: list[Detection] | None) -> np.ndarray | None:
        """Trả về khung hình đã ẩn danh. Không sửa ``frame`` gốc."""
        if not self.cfg.enabled:
            return frame
        cfg = self.cfg
        self.frames += 1
        self.last_regions = []
        self.last_fallback = None

        reason = None
        if cfg.mode != "legacy":
            reason = self._check_fallback(frame, detections)
            if reason is None and self._fallback_left > 0:
                self._fallback_left -= 1
                reason = "fallback_hold"
            elif reason is not None:
                self._fallback_left = max(0, cfg.fallback_hold)
        dets = list(detections or [])
        if reason not in ("detector_error",):
            self._counts.append(len(dets))

        if reason is not None:
            self.fallback_frames += 1
            self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
            self.last_fallback = reason
            # Vẫn cập nhật bộ nhớ để khi thoát fallback các vùng bám vết còn đúng.
            if dets:
                self._update_memory(dets)
            if cfg.fallback == "drop":
                self.dropped_frames += 1
                return None
            return obscure_full_frame(frame)

        out = frame.copy()
        for kind, box in self.regions(frame, dets):
            if obscure(out, box, cfg.method, cfg.blur_kernel):
                c = _clip(box, out.shape[1], out.shape[0])
                self.last_regions.append((kind, c))
                if kind == "face":
                    self.faces_blurred += 1
                elif kind == "plate":
                    self.plates_blurred += 1
                elif kind == "held":
                    self.held_regions += 1
                elif kind == "secondary":
                    self.secondary_regions += 1
                else:
                    self.zone_regions += 1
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
            self.zone_regions += 1
            self.last_regions.append(("zone", (x, y, x + bw, y + bh)))
        return out

    @property
    def stats(self) -> dict:
        return {
            "frames": self.frames,
            "faces_blurred": self.faces_blurred,
            "plates_blurred": self.plates_blurred,
            "held_regions": self.held_regions,
            "zone_regions": self.zone_regions,
            "secondary_regions": self.secondary_regions,
            "fallback_frames": self.fallback_frames,
            "dropped_frames": self.dropped_frames,
            "fallback_reasons": dict(self.fallback_reasons),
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
    Detector ném lỗi ở frame nào thì frame đó bị che toàn bộ (không dừng giữa chừng
    để lại file dở dang, cũng không ghi frame chưa che).
    """
    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {src_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(dst_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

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
    finally:
        cap.release()
        writer.release()

    stats = anon.stats
    stats["frames"] = idx
    write_marker(dst_path, cfg, stats)
    return stats


# --------------------------------------------------------------------------- #
#  Dấu "đã ẩn danh" cạnh file video - dashboard chỉ phát video có dấu này
# --------------------------------------------------------------------------- #
def marker_path(video: str | Path) -> Path:
    from pathlib import Path as _P

    v = _P(video)
    return v.with_name(v.name + ".privacy.json")


def _sha256_file(path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_marker(video: str | Path, cfg: PrivacyConfig, stats: dict | None = None,
                 synthetic: bool = False) -> Path:
    """Ghi ``<video>.privacy.json``: cấu hình che + thống kê + SHA-256 của file.

    SHA-256 ràng dấu với đúng file đó: thay file video khác vào cùng tên thì dấu
    không còn khớp và dashboard từ chối phát.
    """
    import json
    from datetime import datetime

    m = marker_path(video)
    m.write_text(json.dumps({
        "anonymized": not synthetic,
        # Video mô phỏng: không có người/biển số thật nên không cần che.
        "synthetic": synthetic,
        "created": datetime.now().isoformat(timespec="seconds"),
        "mode": cfg.mode, "method": cfg.method, "fallback": cfg.fallback,
        "hold_frames": cfg.hold_frames, "secondary": cfg.secondary,
        "sha256": _sha256_file(video),
        "stats": stats or {},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return m


def is_anonymized(video: str | Path) -> bool:
    import json

    m = marker_path(video)
    try:
        meta = json.loads(m.read_text(encoding="utf-8"))
        return bool(meta.get("anonymized")) and meta.get("sha256") == _sha256_file(video)
    except (OSError, ValueError):
        return False


def is_servable(video: str | Path) -> bool:
    """Được phép phát qua dashboard: đã ẩn danh, hoặc là video mô phỏng (có dấu)."""
    import json

    m = marker_path(video)
    try:
        meta = json.loads(m.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not (meta.get("anonymized") or meta.get("synthetic")):
        return False
    try:
        return meta.get("sha256") == _sha256_file(video)
    except OSError:
        return False


def v21_config(**kw) -> PrivacyConfig:
    """PrivacyConfig với đúng các giá trị mặc định của v2.1."""
    base = dict(enabled=True, mode="failsafe", pad=0.20, hold_frames=30, hold_growth=0.03,
                small_box_px=64, face_ratio=0.28, plate_band=(0.55, 0.95), fallback="frame",
                dropout_ratio=0.35, dropout_min_prev=3.0, dropout_window=15,
                fallback_hold=10, min_brightness=20.0, motion=False)
    base.update(kw)
    return PrivacyConfig(**base)
