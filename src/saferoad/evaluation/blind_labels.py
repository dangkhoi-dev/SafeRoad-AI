"""Đánh giá mù trên camera độc lập (góp ý mục 3).

Quy trình (chi tiết ở docs/protocol_danh_gia_doc_lap_v1.md):

1. **Khoá cấu hình** trước khi xem video mới: ``lock_config`` ghi hash của file
   cấu hình, trọng số, mã nguồn (git nếu có) và các tham số quan trọng.
2. **Hai người gán nhãn độc lập, xem TOÀN BỘ đoạn video tính recall TRƯỚC khi
   thấy danh sách cảnh báo.** Mỗi người lưu một CSV theo mẫu
   ``docs/templates/nhan_su_kien_mu.csv``: mốc thời gian, vị trí (pixel), loại
   hai phương tiện, loại sự kiện, lý do. Không có ID track - người không nhìn thấy
   ID của máy, nên "cặp xe" được xác định bằng thời gian + vị trí + loại xe.
3. ``consensus`` ghép nhãn hai người (cùng dung sai), tách nhãn đồng thuận và nhãn
   bất đồng (bất đồng phải ngồi lại xử lý, KHÔNG lấy trung bình).
4. ``match_events`` ghép cảnh báo hệ thống với nhãn đồng thuận **một-một**, theo
   lệch thời gian tăng dần, trong dung sai thời gian + bán kính pixel đã công bố,
   và loại phương tiện phải khớp (không phân biệt thứ tự). Một sự kiện thật chỉ
   được tính TP một lần; cảnh báo thứ hai trên cùng sự kiện là FP và được đánh
   dấu ``duplicate_of`` để người đọc thấy.
5. ``camera_report`` báo cáo theo camera: thời lượng, số sự kiện thật, TP/FP/FN,
   P/R/F1, báo nhầm/giờ. Clip chọn lọc chứa sự kiện hiếm tách khỏi video liên tục
   (báo nhầm/giờ chỉ tính trên video liên tục).
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .scoring import f1_score, per_hour, ratio, validate_duration

#: Dung sai ghép mặc định - công bố trước khi xem kết quả.
TIME_TOL_S = 2.0
RADIUS_PX = 150.0

LABEL_FIELDS = ["event_id", "t_peak_s", "t_start_s", "t_end_s", "px_x", "px_y",
                "vehicle_a", "vehicle_b", "event_type", "reason", "reviewer",
                "watched_full_range", "note"]
EVENT_TYPES = {"near_miss", "collision", "harsh_brake_avoid", "other_conflict"}
VEHICLES = {"pedestrian", "bicycle", "motorcycle", "car", "truck"}


@dataclass
class Label:
    event_id: str
    t: float
    px: tuple[float, float]
    classes: frozenset
    event_type: str
    reason: str = ""
    reviewer: str = ""
    t_start: float | None = None
    t_end: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _f(x: str | None) -> float | None:
    x = (x or "").strip().replace(",", ".")
    return float(x) if x else None


def read_labels(path: str | Path) -> tuple[list[Label], bool]:
    """Đọc CSV nhãn mù. Trả về (nhãn, người gán đã xem hết đoạn video hay chưa)."""
    labels: list[Label] = []
    watched = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            watched.append((r.get("watched_full_range") or "").strip().lower() in ("yes", "co", "có", "1", "true"))
            if not (r.get("t_peak_s") or "").strip():
                continue                       # dòng chỉ khai báo "đã xem hết, không có sự kiện"
            et = (r.get("event_type") or "").strip()
            if et not in EVENT_TYPES:
                raise ValueError(f"{path} dòng {i + 2}: loại sự kiện '{et}' không hợp lệ ({sorted(EVENT_TYPES)})")
            va, vb = (r.get("vehicle_a") or "").strip(), (r.get("vehicle_b") or "").strip()
            for v in (va, vb):
                if v not in VEHICLES:
                    raise ValueError(f"{path} dòng {i + 2}: loại xe '{v}' không hợp lệ ({sorted(VEHICLES)})")
            labels.append(Label(
                event_id=r.get("event_id") or f"L{i + 1}", t=float(_f(r["t_peak_s"])),
                px=(float(_f(r.get("px_x")) or 0.0), float(_f(r.get("px_y")) or 0.0)),
                classes=frozenset((va, vb)) if va != vb else frozenset((va,)),
                event_type=et, reason=r.get("reason") or "", reviewer=r.get("reviewer") or "",
                t_start=_f(r.get("t_start_s")), t_end=_f(r.get("t_end_s"))))
    return labels, bool(watched) and all(watched)


def _close(t1, p1, t2, p2, time_tol, radius) -> bool:
    return abs(t1 - t2) <= time_tol and ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5 <= radius


def consensus(a: list[Label], b: list[Label], time_tol: float = TIME_TOL_S,
              radius: float = RADIUS_PX) -> dict[str, Any]:
    """Ghép nhãn hai người. Đồng thuận = cùng sự kiện (thời gian + vị trí + loại xe)."""
    cands = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x.classes == y.classes and _close(x.t, x.px, y.t, y.px, time_tol, radius):
                cands.append((abs(x.t - y.t), i, j))
    cands.sort()
    ua, ub, pairs = set(), set(), []
    for _dt, i, j in cands:
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        pairs.append((a[i], b[j]))
    agreed = []
    disputed_type = []
    for x, y in pairs:
        if x.event_type == y.event_type:
            agreed.append(Label(event_id=f"{x.event_id}+{y.event_id}", t=(x.t + y.t) / 2,
                                px=((x.px[0] + y.px[0]) / 2, (x.px[1] + y.px[1]) / 2),
                                classes=x.classes, event_type=x.event_type,
                                reason=f"{x.reason} | {y.reason}"))
        else:
            disputed_type.append({"a": x.event_id, "b": y.event_id,
                                  "type_a": x.event_type, "type_b": y.event_type, "t": x.t})
    only_a = [x.event_id for i, x in enumerate(a) if i not in ua]
    only_b = [y.event_id for j, y in enumerate(b) if j not in ub]
    n_union = len(pairs) + len(only_a) + len(only_b)
    return {"agreed": agreed, "disputed_type": disputed_type, "only_a": only_a, "only_b": only_b,
            "agreement": ratio(len(agreed), n_union)}


def match_events(events: list[dict], truth: list[Label], time_tol: float = TIME_TOL_S,
                 radius: float = RADIUS_PX) -> dict[str, Any]:
    """Ghép một-một cảnh báo hệ thống (dict từ results.json) với nhãn chuẩn."""
    def ev_classes(e):
        return frozenset((e["cls_a"], e["cls_b"])) if e["cls_a"] != e["cls_b"] else frozenset((e["cls_a"],))

    cands = []
    for i, e in enumerate(events):
        for j, g in enumerate(truth):
            if ev_classes(e) == g.classes and _close(e["t"], tuple(e["location_px"]), g.t, g.px,
                                                     time_tol, radius):
                cands.append((abs(e["t"] - g.t), i, j))
    cands.sort()
    ue, ug, tp = set(), set(), []
    for dt, i, j in cands:
        if i in ue or j in ug:
            continue
        ue.add(i)
        ug.add(j)
        tp.append({"event_id": events[i]["event_id"], "label_id": truth[j].event_id, "dt": round(dt, 3)})
    fp = []
    for i, e in enumerate(events):
        if i in ue:
            continue
        dup = next((truth[j].event_id for _dt, ii, j in cands if ii == i and j in ug), None)
        fp.append({"event_id": e["event_id"], "t": e["t"], "duplicate_of": dup})
    fn = [{"label_id": g.event_id, "t": g.t, "type": g.event_type}
          for j, g in enumerate(truth) if j not in ug]
    return {"tp": tp, "fp": fp, "fn": fn}


def camera_report(camera: dict, events: list[dict], truth: list[Label] | None,
                  time_tol: float = TIME_TOL_S, radius: float = RADIUS_PX) -> dict[str, Any]:
    """Một dòng báo cáo cho một camera / clip. ``truth=None`` = chưa có nhãn."""
    dur = validate_duration(camera["duration_s"])
    row: dict[str, Any] = {k: camera.get(k) for k in (
        "camera_id", "clip_id", "clip_type", "independence", "source", "conditions")}
    row["duration_s"] = dur
    row["n_alerts"] = len(events)
    row["alerts_per_hour"] = per_hour(len(events), dur)
    if truth is None:
        row.update(status="cho_nhan", note="Chưa có nhãn mù đồng thuận - chưa tính được TP/FP/FN, recall.")
        return row
    m = match_events(events, truth, time_tol, radius)
    tp, fp, fn = len(m["tp"]), len(m["fp"]), len(m["fn"])
    row.update(status="da_cham", n_true=len(truth), tp=tp, fp=fp, fn=fn,
               n_duplicate_alerts=sum(1 for x in m["fp"] if x["duplicate_of"]),
               precision=ratio(tp, tp + fp),
               recall=ratio(tp, tp + fn) if truth else None,
               recall_note=None if truth else "0 sự kiện thật trong đoạn đã rà - recall chưa đo được",
               f1=f1_score(tp, fp, fn),
               false_alarms_per_hour=per_hour(fp, dur) if camera.get("clip_type") == "continuous" else None,
               detail=m)
    return row


def lock_config(config_path: str | Path, weights_path: str | Path | None, root: str | Path = ".",
                extra: dict | None = None) -> dict[str, Any]:
    """Ảnh chụp cấu hình phải được ghi TRƯỚC khi xem video độc lập."""
    from ..config import Config

    def sha(p):
        p = Path(p)
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None

    cfg = Config.load(config_path)
    try:
        commit = subprocess.run(["git", "-C", str(root), "describe", "--always", "--dirty"],
                                capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    src = Path(root) / "src" / "saferoad"
    h = hashlib.sha256()
    for f in sorted(src.rglob("*.py")):
        h.update(f.read_bytes())
    c = cfg.conflict
    return {
        "config_path": str(config_path), "config_sha256": sha(config_path),
        "weights": str(weights_path or cfg.detection.weights),
        "weights_sha256": sha(weights_path or cfg.detection.weights),
        "source_tree_sha256": h.hexdigest()[:16], "git": commit,
        "detector": {"backend": cfg.detection.backend, "imgsz": cfg.detection.imgsz,
                     "conf": cfg.detection.conf, "min_box_area": cfg.detection.min_box_area},
        "tracking": {k: getattr(cfg.tracking, k) for k in (
            "track_high_thresh", "track_low_thresh", "new_track_thresh", "match_thresh",
            "track_buffer", "min_hits")},
        "lane_gate": {"same_lane_gate": c.same_lane_gate, "angle_rear_end": c.angle_rear_end,
                      "lateral_half_width_m": c.lateral_half_width_m,
                      "sharp_turn_rate_deg_s": 45.0, "lane_gate_cutin_s": c.lane_gate_cutin_s},
        "thresholds": {"ttc": c.ttc_threshold, "pet": c.pet_threshold,
                       "proximity_gate_m": c.proximity_gate, "min_rel_speed": c.min_rel_speed},
        "calibration": {"n_points": len(cfg.homography.image_points),
                        "frame_size": cfg.homography.frame_size},
        "matching": {"time_tol_s": TIME_TOL_S, "radius_px": RADIUS_PX,
                     "rule": "một-một, lệch thời gian tăng dần, loại xe khớp không thứ tự"},
        **(extra or {}),
    }


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str),
                          encoding="utf-8")
