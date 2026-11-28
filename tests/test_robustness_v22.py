"""Độ bền luồng chạy (góp ý mục 7): đầu vào hỏng phải báo lỗi dễ hiểu, và sản
phẩm dở dang không được xuất hiện như kết quả hoàn tất."""
from __future__ import annotations

import sqlite3
import time

import cv2
import numpy as np
import pytest

from saferoad.config import Config
from saferoad.detection.detector import ReplayDetector, YoloDetector
from saferoad.pipeline.runner import Pipeline, check_calibration_frame

W, H = 320, 240


def _video(path, n=12, size=(W, H)):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for i in range(n):
        f = np.full((size[1], size[0], 3), 40, np.uint8)
        cv2.rectangle(f, (20 + 5 * i, 100), (80 + 5 * i, 140), (200, 200, 200), -1)
        wr.write(f)
    wr.release()
    return path


def _cfg(tmp_path, src) -> Config:
    c = Config()
    c.video.source = str(src)
    c.video.write_overlay = False
    c.behavior.model_path = str(tmp_path / "none.joblib")
    c.db_path = str(tmp_path / "s.db")
    return c


class _Boom(ReplayDetector):
    """Detector hỏng ở frame thứ ``at`` - mô phỏng tác vụ dừng giữa chừng."""

    def __init__(self, at: int):
        super().__init__({})
        self.at = at

    def detect(self, frame, frame_idx=0):
        if frame_idx >= self.at:
            raise KeyboardInterrupt("dừng giữa chừng")
        return []


def test_corrupt_video_gives_clear_error(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00not a video" * 100)
    with pytest.raises(FileNotFoundError, match="Không mở được video"):
        Pipeline(_cfg(tmp_path, bad), detector=ReplayDetector({}), write_db=False).run(0)


def test_empty_file_gives_clear_error(tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        Pipeline(_cfg(tmp_path, empty), detector=ReplayDetector({}), write_db=False).run(0)


def test_zero_frames_read_is_an_error_not_infinite_fps(tmp_path):
    # Trước v2.2: 0 frame => "thành công", processing_fps = 1e9.
    src = _video(tmp_path / "v.mp4", n=5)
    c = _cfg(tmp_path, src)
    c.video.start_frame = 50                     # vượt độ dài video
    with pytest.raises(RuntimeError, match="Không đọc được khung hình nào"):
        Pipeline(c, detector=ReplayDetector({}), write_db=False).run(0)


def test_missing_weights_message(tmp_path):
    c = Config()
    c.detection.weights = str(tmp_path / "khong_co.pt")
    with pytest.raises(FileNotFoundError, match="download_assets"):
        YoloDetector(c.detection)


def test_calibration_resolution_mismatch_rejected(tmp_path):
    street = Config.load("configs/street.yaml")
    assert street.homography.frame_size == [1920, 1080]
    with pytest.raises(ValueError, match="khác độ phân giải"):
        check_calibration_frame(street.homography, 1280, 720)
    check_calibration_frame(street.homography, 1920, 1080)       # khớp: không lỗi
    street.homography.frame_size = []
    check_calibration_frame(street.homography, 640, 360)     # không có frame_size: chỉ cảnh báo


def test_calibration_mismatch_stops_pipeline(tmp_path):
    src = _video(tmp_path / "v.mp4")
    c = _cfg(tmp_path, src)
    street = Config.load("configs/street.yaml")
    c.homography = street.homography
    with pytest.raises(ValueError, match="khác độ phân giải"):
        Pipeline(c, detector=ReplayDetector({}), write_db=False).run(0)


def test_interrupted_run_leaves_no_finished_overlay_and_marks_session_failed(tmp_path):
    src = _video(tmp_path / "v.mp4", n=12)
    c = _cfg(tmp_path, src)
    c.video.write_overlay = True
    c.video.overlay_path = str(tmp_path / "overlay.mp4")
    c.privacy.enabled = False
    c.privacy.allow_unblurred_output = True           # chỉ để kiểm tra dấu "synthetic"
    with pytest.raises(KeyboardInterrupt):
        Pipeline(c, detector=_Boom(at=6), write_db=True).run(0)
    assert not (tmp_path / "overlay.mp4").exists()
    assert not (tmp_path / "overlay.mp4.privacy.json").exists()
    con = sqlite3.connect(tmp_path / "s.db")
    status, frames = con.execute("SELECT status, total_frames FROM sessions").fetchone()
    assert status == "failed" and frames == 6


def test_completed_run_reports_wall_fps_and_decode(tmp_path):
    src = _video(tmp_path / "v.mp4", n=12)
    c = _cfg(tmp_path, src)
    res = Pipeline(c, detector=ReplayDetector({}), write_db=True).run(0)
    s = res.summary()
    assert s["n_frames"] == 12
    assert 0 < s["wall_fps"] < 1e6 and s["processing_fps"] < 1e6
    assert "decode_ms_median" in s
    con = sqlite3.connect(tmp_path / "s.db")
    assert con.execute("SELECT status FROM sessions").fetchone()[0] == "done"


def test_old_database_gets_status_column(tmp_path):
    from saferoad.storage.db import EventStore

    p = tmp_path / "old.db"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL,"
                " source TEXT NOT NULL, site TEXT, fps REAL, total_frames INTEGER DEFAULT 0, config_json TEXT)")
    con.execute("INSERT INTO sessions (started_at, source) VALUES ('2026-01-01', 'x')")
    con.commit()
    con.close()
    EventStore(p)
    assert sqlite3.connect(p).execute("SELECT status FROM sessions").fetchone()[0] == "unknown"


def test_job_with_corrupt_upload_ends_in_error_without_results(tmp_path):
    from saferoad.dashboard.jobs import JobManager

    bad = tmp_path / "up" / "x.mp4"
    bad.parent.mkdir()
    bad.write_bytes(b"garbage" * 50)
    jm = JobManager(work_dir=tmp_path / "jobs", root=".")
    job = jm.submit(bad, "uncalibrated", owned_upload=True)
    for _ in range(100):
        if job.state in ("done", "error"):
            break
        time.sleep(0.05)
    assert job.state == "error" and "Không đọc được video" in job.error
    assert jm.results_path(job.job_id) is None and jm.video_path(job.job_id) is None
    assert not bad.exists()                          # upload vẫn bị xoá ngay


def test_event_trace_export(tmp_path):
    """--trace-events: mỗi cảnh báo kèm quỹ đạo hai xe để truy nguyên (mục 5)."""
    import json

    from saferoad.types import ConflictEvent, ConflictType, RiskLevel, Track, TrackState, VehicleClass
    from saferoad.pipeline.runner import PipelineResult

    tr = {i: Track(i, VehicleClass.CAR, history=[TrackState(k, k / 10, (0, 0, 1, 1), (0, 0), (k, i), (1, 0))
                                                for k in range(100)]) for i in (1, 2)}
    ev = ConflictEvent(event_id="CF1", frame_idx=50, t=5.0, track_a=1, track_b=2, cls_a=VehicleClass.CAR,
                       cls_b=VehicleClass.CAR, ttc=1.0, pet=None, conflict_type=ConflictType.REAR_END,
                       risk_score=1, risk_level=RiskLevel.LOW, location=(0, 0), location_px=(0, 0),
                       approach_angle=0, rel_speed=3, gap=1)
    res = PipelineResult(events=[ev], tracks=tr)
    Pipeline.export_json(res, tmp_path / "r.json", trace_s=1.0)
    d = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["events"][0]
    assert set(d["trace"]) == {"1", "2"} and len(d["trace"]["1"]) == 21
    assert d["t_open"] is None and "t_emit" in d
