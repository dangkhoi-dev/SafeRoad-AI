"""Chọn tham số ngoại lệ nhập làn của cổng cùng làn - CHỈ trên seed phát triển (0-29).

    python scripts/lane_gate_cutin_tuning.py --mode trend    --out data/outputs/lane_gate_cutin_tuning_dev_trend.json
    python scripts/lane_gate_cutin_tuning.py --mode velocity --out data/outputs/lane_gate_cutin_tuning_dev_velocity.json

Mục tiêu: lấy lại ca xe máy nhập làn (S2) mà không làm tăng báo nhầm ở ca chạy song
song (S1). Mỗi dòng là một cặp (lane_gate_cutin_s, lane_gate_cutin_min_speed);
dòng cutin_s = 0 là cổng v2.0/2.1 không có ngoại lệ.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import lane_gate_scenarios as L  # noqa: E402
from saferoad.config import Config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("trend", "velocity"), default="trend")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = Config.load(ROOT / "configs" / "street.yaml")
    cfg.conflict.lane_gate_cutin_mode = args.mode
    cases = {}
    for lat in (2.4, 3.5):
        for sig in (0.15, 0.35):
            cases[f"S1_{lat}_{sig}"] = (L.scen_parallel(lat=lat), L.RunSpec(sigma=sig))
    for lat0 in (2.5, 3.5):
        for dur in (1.5, 2.5, 4.0):
            cases[f"S2_{lat0}_{dur}"] = (L.scen_cutin(dur, lat0=lat0), L.RunSpec(sigma=0.15))
    grid = [(0.0, 0.0)] + list(itertools.product((1.0, 1.5, 2.0), (0.4, 0.7, 1.0)))
    rows = []
    for cs, ms in grid:
        L.CUTIN_S, L.CUTIN_MIN_SPEED = cs, ms
        var = "gate" if cs == 0 else "gate_cutin"
        fp, rec, lag = [], [], []
        for k, ((a, b), spec) in cases.items():
            runs = [L.run_pipeline(a, b, spec, var, s, cfg) for s in L.DEV_SEEDS]
            rate = sum(r["alert"] for r in runs) / len(runs)
            if k.startswith("S1"):
                fp.append(rate)
            else:
                rec.append(rate)
                t1 = L.truth_summary(a, b, spec.t_end)["t_first_ttc_lt3"]
                lag += [r["t_open"] - t1 for r in runs if r["alert"]]
        row = {"mode": args.mode, "cutin_s": cs, "min_speed": ms,
               "s1_fp_rate": round(float(np.mean(fp)), 3),
               "s2_alert_rate": round(float(np.mean(rec)), 3),
               "s2_open_lag_median": round(float(np.median(lag)), 2) if lag else None}
        print(row, flush=True)
        rows.append(row)
    Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
