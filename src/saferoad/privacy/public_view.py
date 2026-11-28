"""Số liệu cho vai trò công khai: chỉ gộp theo ô lưới + khung 15 phút, k ≥ 5 (F10).

Bản đánh giá v2.2: API công khai trả từng sự kiện kèm ``frame_idx``, ``t``,
``location_px``, ``track_a/track_b`` và một bảng "hành vi nguy hiểm" theo từng xe
(759/850 xe bị gắn cờ trên video đại lộ). Ghép với video hay một nguồn khác, các
trường đó đủ để lần ra một chiếc xe cụ thể lúc mấy giờ ở đâu - đúng điều dự án
cam kết không làm (không dùng để xử phạt cá nhân).

Quy tắc cho người chưa đăng nhập (và trang tĩnh):

* sự kiện gộp vào ô ``grid_m`` × ``grid_m`` mét trên mặt đất và khung ``window_s``
  giây; ô nào có ít hơn ``k`` sự kiện thì **bỏ hẳn** (chỉ cộng vào tổng bị ẩn);
* trong một ô, số đếm con (theo loại, rủi ro cao) nhỏ hơn ``k`` thì ghi ``None``;
* không có mã sự kiện, mốc thời gian chính xác, frame, toạ độ ảnh, mã track;
* hành vi: chỉ số đếm theo loại hành vi (≥ k), không có bảng theo từng xe;
* điểm nóng: chỉ điểm có ≥ k sự kiện.

Người có vai trò viewer trở lên (đăng nhập, có ghi nhật ký) vẫn xem chi tiết.
Người tải video lên xem chi tiết lượt chạy của chính mình (mã job 128 bit).
"""

from __future__ import annotations

import math
from collections import Counter

K_MIN = 5
WINDOW_S = 900.0
GRID_M = 10.0


def _sub(n: int, k: int) -> int | None:
    return n if n >= k else None


def _merge_small(counts: dict[str, int], k: int) -> dict[str, int]:
    """Giữ loại có ≥ k; các loại nhỏ hơn gộp vào ``other`` để không lần được."""
    big = {t: n for t, n in counts.items() if n >= k}
    rest = sum(n for t, n in counts.items() if n < k)
    if rest:
        big["other"] = rest
    return big


def public_view(payload: dict, k: int = K_MIN, window_s: float = WINDOW_S,
                grid_m: float = GRID_M) -> dict:
    events = payload.get("events") or []
    buckets: dict[tuple[int, int, int], dict] = {}
    no_loc = 0
    for e in events:
        loc = e.get("location") or [None, None]
        try:
            x, y = float(loc[0]), float(loc[1])
        except (TypeError, ValueError, IndexError):
            no_loc += 1
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            no_loc += 1
            continue
        key = (math.floor(x / grid_m), math.floor(y / grid_m),
               int(float(e.get("t") or 0.0) // window_s))
        b = buckets.setdefault(key, {"n": 0, "high": 0, "risk": 0.0, "types": Counter()})
        b["n"] += 1
        b["high"] += e.get("risk_level") == "high"
        b["risk"] += float(e.get("risk_score") or 0.0)
        b["types"][e.get("conflict_type") or "unknown"] += 1

    rows, hidden = [], no_loc
    for (cx, cy, w), b in sorted(buckets.items(), key=lambda kv: (kv[0][2], -kv[1]["n"])):
        if b["n"] < k:
            hidden += b["n"]
            continue
        rows.append({
            "cell_m": [round(cx * grid_m, 1), round(cy * grid_m, 1),
                       round((cx + 1) * grid_m, 1), round((cy + 1) * grid_m, 1)],
            "window_s": [w * window_s, (w + 1) * window_s],
            "count": b["n"],
            "high_risk": _sub(b["high"], k),
            "mean_risk": round(b["risk"] / b["n"]),
            "by_type": {t: _sub(n, k) for t, n in sorted(b["types"].items())},
        })

    # Dòng thời gian theo khung 15 phút (khung < k sự kiện => None).
    per_win: Counter = Counter(int(float(e.get("t") or 0.0) // window_s) for e in events)
    high_win: Counter = Counter(int(float(e.get("t") or 0.0) // window_s)
                                for e in events if e.get("risk_level") == "high")
    n_win = max(per_win) + 1 if per_win else 0
    timeline = [{"t": w * window_s, "count": _sub(per_win[w], k),
                 "severe": _sub(high_win[w], k)} for w in range(n_win)]

    by_type = _merge_small(Counter(e.get("conflict_type") or "unknown" for e in events), k)
    labels = Counter(b.get("label_vi") or b.get("label") or "?"
                     for b in (payload.get("behaviors") or []))
    rm = payload.get("risk_map") or {}
    hotspots = [{kk: v for kk, v in h.items() if kk != "label"}
                for h in (rm.get("hotspots") or []) if int(h.get("event_count", 0)) >= k]
    risk_map = {kk: v for kk, v in rm.items() if kk not in ("hotspots", "cells")}
    risk_map["hotspots"] = hotspots
    # Bản đồ mật độ là tổng cả kỳ, không có thời gian; vẫn bỏ nếu cả kỳ < k sự kiện.
    risk_map["cells"] = (rm.get("cells") or []) if len(events) >= k else []

    return {
        "k": k, "window_s": window_s, "grid_m": grid_m,
        "total_events": len(events),
        "hidden_events": hidden,
        "buckets": rows,
        "timeline": timeline,
        "by_type": by_type,
        "behavior_counts": {lb: n for lb, n in labels.most_common() if n >= k},
        "risk_map": risk_map,
    }


def public_summary(summary: dict, k: int = K_MIN) -> dict:
    """Tóm tắt cho người chưa đăng nhập: số đếm theo loại nhỏ hơn k gộp vào ``other``."""
    out = dict(summary or {})
    if isinstance(out.get("by_type"), dict):
        out["by_type"] = _merge_small({t: int(n) for t, n in out["by_type"].items()}, k)
    return out
