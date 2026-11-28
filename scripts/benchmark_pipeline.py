"""Đo tốc độ luồng demo theo từng bước và ghi rõ điều kiện đo (góp ý mục 7).

    python scripts/benchmark_pipeline.py --config configs/street.yaml \
        --source data/samples/demo_sample.mp4 --max-frames 300 --out data/outputs/benchmark.json

Ghi lại: máy (CPU, số luồng, RAM, GPU nếu có), phiên bản thư viện, độ phân giải
và FPS của video, detector + trọng số, số frame, và cho từng lần chạy:

* ``processing_fps``: 1000 / trung vị độ trễ phần XỬ LÝ một frame (detect → track
  → quỹ đạo → xung đột → ẩn danh → overlay), KHÔNG gồm đọc/giải mã video - đây là
  định nghĩa của con số 14,9 FPS trong README;
* ``wall_fps``: số frame / tổng thời gian chạy (gồm giải mã, ghi video, mọi lúc
  chờ) - tốc độ đầu-cuối thật;
* thời gian trung bình từng bước (ms/frame) và trung vị giải mã;
* độ trễ chốt sự kiện ``t_emit - t`` (đỉnh nguy hiểm → lúc sự kiện được ghi).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from saferoad.config import Config  # noqa: E402
from saferoad.pipeline.runner import Pipeline  # noqa: E402


def machine_info() -> dict:
    info = {"os": platform.platform(), "python": platform.python_version(),
            "cpu_count_logical": os.cpu_count(), "processor": platform.processor()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
        mem = Path("/proc/meminfo").read_text().split()
        info["ram_gb"] = round(int(mem[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        info["torch"] = None
    for mod in ("ultralytics", "numpy"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = None
    info["opencv"] = cv2.__version__
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/street.yaml")
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--repeat", type=int, default=2, help="số lần chạy mỗi biến thể")
    ap.add_argument("--variants", default="core,privacy_overlay",
                    help="core = không overlay/ẩn danh; privacy_overlay = có ẩn danh + ghi overlay")
    ap.add_argument("--out", default="data/outputs/benchmark.json")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"Không mở được video {args.source}")
        return 2
    vinfo = {"source": args.source, "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
             "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
             "fps": cap.get(cv2.CAP_PROP_FPS), "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()

    runs = []
    for variant in args.variants.split(","):
        for rep in range(args.repeat):
            cfg = Config.load(args.config)
            cfg.video.source = args.source
            cfg.video.max_frames = args.max_frames
            if args.weights:
                cfg.detection.weights = args.weights
            # Video demo khác độ phân giải lúc hiệu chuẩn => chạy chế độ xấp xỉ.
            fs = cfg.homography.frame_size
            if fs and (fs[0], fs[1]) != (vinfo["width"], vinfo["height"]):
                cfg.homography.image_points, cfg.homography.world_points = [], []
                cfg.homography.frame_size = []
                cfg.conflict.analysis_region_px = []
            out_dir = Path(args.out).parent / "benchmark_runs"
            out_dir.mkdir(parents=True, exist_ok=True)
            if variant == "core":
                cfg.video.write_overlay = False
                cfg.privacy.enabled = False
            else:
                cfg.video.write_overlay = True
                cfg.video.overlay_path = str(out_dir / f"overlay_{rep}.mp4")
                cfg.privacy.enabled = True
            t0 = time.perf_counter()
            res = Pipeline(cfg, write_db=False).run(progress_every=0)
            total = time.perf_counter() - t0
            s = res.summary()
            lag = [e.t_emit - e.t for e in res.events if e.t_emit is not None]
            runs.append({
                "variant": variant, "repeat": rep, "n_frames": s["n_frames"],
                "processing_fps": s["processing_fps"], "wall_fps": s["wall_fps"],
                "wall_seconds_incl_model_load": round(total, 2),
                "frame_latency_median_ms": s["frame_latency_median_ms"],
                "frame_latency_p95_ms": s["frame_latency_p95_ms"],
                "decode_ms_median": s["decode_ms_median"],
                "stage_ms_mean": s["latency_ms"], "detector": s["detector"],
                "weights": cfg.detection.weights, "imgsz": cfg.detection.imgsz,
                "backend": cfg.detection.backend, "n_events": s["total_events"],
                "emit_minus_peak_s": lag,
            })
            print(json.dumps(runs[-1], ensure_ascii=False), flush=True)

    payload = {"machine": machine_info(), "video": vinfo, "config": args.config,
               "max_frames": args.max_frames, "runs": runs,
               "definitions": {
                   "processing_fps": "1000 / trung vị độ trễ xử lý một frame, không gồm giải mã video",
                   "wall_fps": "số frame / thời gian vòng lặp chính (gồm giải mã, ghi video)",
                   "wall_seconds_incl_model_load": "gồm cả nạp model và khởi tạo"}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✓ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
