"""Kiểm toán rò rỉ: đo xem vùng nhạy cảm còn giữ được bao nhiêu chi tiết sau khi che.

Không tin vào việc "đã gọi hàm làm mờ" - phải đo trên ảnh đầu ra. Hai cách:

* **Có nhãn vùng thật** (video mô phỏng, hoặc vài trăm frame gán tay từ video
  thật): so chi tiết tần số cao của vùng gốc với vùng đầu ra. Vùng còn giữ được
  cấu trúc cạnh (tương quan cao) = rò rỉ. Đây là thước đo chính trong kiểm thử.
* **Không có nhãn** (video thật): chạy bộ dò độc lập (Haar) lên video ĐÃ che;
  còn tìm thấy mặt/biển số = nghi rò rỉ, đưa frame đó cho người rà soát.
"""

from __future__ import annotations

import cv2
import numpy as np

#: Chỉ số giữ chi tiết (tương quan cao tần × tỉ lệ năng lượng) vượt ngưỡng => rò rỉ.
#: Vùng không che: ≈ 1.0; khảm ô 8 px: < 0.1 (đo trên chữ biển số giả).
LEAK_CORR = 0.35


def _highpass(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 1.2)


def detail_retention(original: np.ndarray, output: np.ndarray, box) -> float | None:
    """Mức giữ chi tiết cao tần trong ``box`` (0 = mất hết, 1 = nguyên vẹn).

    ``None`` nếu vùng ngoài khung hoặc quá phẳng (không có gì để lộ).
    """
    h, w = original.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    a = original[y1:y2, x1:x2]
    b = output[y1:y2, x1:x2]
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    ha, hb = _highpass(a).ravel(), _highpass(b).ravel()
    if ha.std() < 2.0:
        return None
    if hb.std() < 1e-6:
        return 0.0
    # Tương quan × tỉ lệ năng lượng chi tiết: tương quan đơn thuần không phân
    # biệt được một gợn sáng mờ nhạt (cùng chỗ với tấm biển, nhưng không đọc
    # được) với nét chữ còn nguyên. Nhân thêm biên độ còn lại mới đo đúng "đọc được".
    corr = float(np.corrcoef(ha, hb)[0, 1])
    energy = min(1.0, float(hb.std() / ha.std()))
    return max(0.0, corr) * energy


def is_leak(original: np.ndarray, output: np.ndarray, box, thr: float = LEAK_CORR) -> bool:
    r = detail_retention(original, output, box)
    return r is not None and r > thr


def audit_frames(pairs, thr: float = LEAK_CORR) -> dict:
    """``pairs``: iterable ``(frame_idx, original, output, [box, ...])``.

    Trả về số vùng, số vùng rò rỉ, số frame có ít nhất một vùng rò rỉ.
    """
    n_regions = n_leaks = n_frames = n_leak_frames = 0
    leak_frames: list[int] = []
    for idx, orig, out, boxes in pairs:
        n_frames += 1
        leaked = False
        for box in boxes:
            r = detail_retention(orig, out, box)
            if r is None:
                continue
            n_regions += 1
            if r > thr:
                n_leaks += 1
                leaked = True
        if leaked:
            n_leak_frames += 1
            leak_frames.append(idx)
    return {
        "frames": n_frames,
        "regions": n_regions,
        "leaked_regions": n_leaks,
        "leaked_frames": n_leak_frames,
        "leak_rate_regions": round(n_leaks / n_regions, 4) if n_regions else 0.0,
        "leak_rate_frames": round(n_leak_frames / n_frames, 4) if n_frames else 0.0,
        "first_leak_frames": leak_frames[:20],
    }


def audit_video_unlabeled(path: str, every: int = 15, max_flags: int = 200) -> dict:
    """Quét video ĐÃ che bằng Haar; trả về các frame nghi còn mặt/biển số."""
    from .anonymize import HaarSecondary

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    haar = HaarSecondary(scale=1.0)
    if not haar.available:
        cap.release()
        # suspect_regions = None (KHÔNG phải 0): chưa kiểm thì không được báo "0 nghi vấn".
        return {"available": False, "frames_checked": 0, "suspect_regions": None, "flags": [],
                "note": f"KHÔNG kiểm toán được: {haar.reason}. Cài opencv-python<5 hoặc "
                        "opencv-contrib-python, hoặc rà tay toàn bộ video."}
    idx = checked = 0
    flags: list[dict] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every == 0:
                checked += 1
                for kind, box in haar.detect(frame):
                    if len(flags) < max_flags:
                        flags.append({"frame": idx, "kind": kind,
                                      "box": [int(v) for v in box]})
            idx += 1
    finally:
        cap.release()
    return {"available": True, "frames_checked": checked, "suspect_regions": len(flags), "flags": flags,
            "note": "Haar có báo nhầm; mọi cờ cần người xem lại trước khi phát hành video."}
