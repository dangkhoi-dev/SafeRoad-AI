"""Đánh giá mù cổng cùng làn trên camera độc lập (góp ý mục 3).

Bước 1 - khoá cấu hình TRƯỚC khi mở video mới:

    python scripts/independent_eval.py lock --config configs/street.yaml \
        --out data/outputs/independent/config_lock.json

Bước 2 - chạy cùng đầu vào, cùng cấu hình, chỉ khác cổng cùng làn:

    python -m saferoad run --config configs/<camera>.yaml --source <video> --no-overlay --no-db \
        --output data/outputs/independent/<clip>/gate_on
    python -m saferoad run --config configs/<camera>.yaml --source <video> --no-overlay --no-db \
        --no-lane-gate --output data/outputs/independent/<clip>/gate_off

Bước 3 - hai người gán nhãn mù (docs/templates/nhan_su_kien_mu.csv), xem hết đoạn
video trước khi thấy cảnh báo. Khai báo mọi clip trong manifest
(docs/templates/manifest_danh_gia_doc_lap.yaml), rồi:

    python scripts/independent_eval.py score --manifest data/outputs/independent/manifest.yaml \
        --out data/outputs/independent/report.json

Clip chưa có nhãn được ghi trạng thái ``cho_nhan`` (chưa tính recall), không ghi 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saferoad.evaluation.blind_labels import (  # noqa: E402
    RADIUS_PX,
    TIME_TOL_S,
    camera_report,
    consensus,
    lock_config,
    read_labels,
    write_json,
)
from saferoad.evaluation.scoring import f1_score, per_hour, ratio  # noqa: E402


def _events(path: str | None) -> list[dict] | None:
    if not path or not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))["events"]


def score(manifest: dict, base: Path) -> dict:
    tol = float(manifest.get("time_tol_s", TIME_TOL_S))
    rad = float(manifest.get("radius_px", RADIUS_PX))
    clips_out = []
    for clip in manifest.get("clips", []):
        rp = lambda k: str(base / clip[k]) if clip.get(k) else None  # noqa: E731
        truth = None
        cons = None
        lab = [read_labels(base / p) for p in clip.get("labels", [])]
        if len(lab) >= 2:
            watched = all(w for _l, w in lab)
            cons = consensus(lab[0][0], lab[1][0], tol, rad)
            if watched and not cons["disputed_type"] and not cons["only_a"] and not cons["only_b"]:
                truth = cons["agreed"]
        row = {"clip": clip.get("clip_id"), "camera_id": clip.get("camera_id")}
        if cons is not None:
            row["label_agreement"] = {
                "agreed": len(cons["agreed"]), "only_a": cons["only_a"], "only_b": cons["only_b"],
                "disputed_type": cons["disputed_type"], "both_watched_full_range": all(w for _l, w in lab)}
            if truth is None:
                row["label_status"] = ("bat_dong - hai người phải ngồi lại xử lý các nhãn lệch "
                                       "(không lấy trung bình), rồi chấm lại")
        for variant in ("gate_on", "gate_off"):
            ev = _events(rp(f"results_{variant}"))
            if ev is None:
                row[variant] = {"status": "chua_chay", "note": f"thiếu results_{variant}"}
                continue
            row[variant] = camera_report(clip, ev, truth, tol, rad)
        on, off = row.get("gate_on", {}), row.get("gate_off", {})
        if on.get("status") == "da_cham" and off.get("status") == "da_cham":
            tp_on = {x["label_id"] for x in on["detail"]["tp"]}
            tp_off = {x["label_id"] for x in off["detail"]["tp"]}
            row["gate_effect"] = {
                "false_alarms_removed": off["fp"] - on["fp"],
                "true_events_lost_by_gate": sorted(tp_off - tp_on),
                "true_events_kept": len(tp_off & tp_on),
                "true_events_gained": sorted(tp_on - tp_off)}
        clips_out.append(row)

    # Tổng hợp theo camera, tách video liên tục và clip chọn lọc.
    per_cam: dict = defaultdict(lambda: defaultdict(lambda: {"duration_s": 0.0, "tp": 0, "fp": 0, "fn": 0,
                                                             "n_true": 0, "clips": 0, "complete": True}))
    for clip, row in zip(manifest.get("clips", []), clips_out):
        for variant in ("gate_on", "gate_off"):
            r = row.get(variant, {})
            agg = per_cam[(clip.get("camera_id"), clip.get("clip_type", "continuous"))][variant]
            agg["clips"] += 1
            agg["duration_s"] += float(clip.get("duration_s") or 0)
            if r.get("status") != "da_cham":
                agg["complete"] = False
                continue
            for k in ("tp", "fp", "fn", "n_true"):
                agg[k] += r[k]
    cams = []
    for (cam, ctype), variants in per_cam.items():
        for variant, a in variants.items():
            out = {"camera_id": cam, "clip_type": ctype, "variant": variant, **a}
            if a["complete"]:
                out.update(precision=ratio(a["tp"], a["tp"] + a["fp"]),
                           recall=ratio(a["tp"], a["tp"] + a["fn"]) if a["n_true"] else None,
                           recall_note=None if a["n_true"] else "chưa có sự kiện thật độc lập - recall chưa đo được",
                           f1=f1_score(a["tp"], a["fp"], a["fn"]),
                           false_alarms_per_hour=per_hour(a["fp"], a["duration_s"])
                           if ctype == "continuous" else None)
            else:
                out["status"] = "chua_du_nhan_hoac_ket_qua"
            cams.append(out)
    return {"matching": {"time_tol_s": tol, "radius_px": rad}, "clips": clips_out, "per_camera": cams}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lk = sub.add_parser("lock")
    lk.add_argument("--config", required=True)
    lk.add_argument("--weights", default=None)
    lk.add_argument("--out", default="data/outputs/independent/config_lock.json")
    sc = sub.add_parser("score")
    sc.add_argument("--manifest", required=True)
    sc.add_argument("--out", default="data/outputs/independent/report.json")
    args = ap.parse_args()
    if args.cmd == "lock":
        if Path(args.out).exists():
            print(f"{args.out} đã có - cấu hình đã khoá. Xoá file này chỉ khi bắt đầu một vòng đánh giá MỚI.")
            return 1
        rep = lock_config(args.config, args.weights, ROOT)
        write_json(args.out, rep)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8")) or {}
    rep = score(manifest, Path(args.manifest).parent)
    write_json(args.out, rep)
    for c in rep["per_camera"]:
        print(c)
    print(f"✓ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
