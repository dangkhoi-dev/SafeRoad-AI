"""Chạy pipeline thật trên video người dùng tải lên - phục vụ bản demo trực tuyến.

Hội đồng nhận xét bản trực tuyến cũ "chỉ là dashboard tính sẵn". Module này cho
phép bất kỳ ai mở trang demo tải một đoạn video lên (hoặc bấm chạy video mẫu)
và xem **chính pipeline YOLO → ByteTrack → TTC/PET → Risk** chạy trên đó: tiến
độ theo từng khung hình, video overlay, danh sách cảnh báo và bảng đối soát.

Giới hạn để chạy được trên máy chủ CPU miễn phí: tối đa ``max_seconds`` giây
video, mỗi lúc một job, file tối đa ``max_mb`` MB.
"""

from __future__ import annotations

import json
import logging
import secrets
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from ..config import Config

log = logging.getLogger(__name__)

#: Cấu hình chọn được khi chạy thử. Video tải lên không có hiệu chuẩn thì
#: homography là xấp xỉ - giao diện phải nói rõ điều đó.
PRESETS: dict[str, dict[str, Any]] = {
    "uncalibrated": {
        "label": "Video bất kỳ (chưa hiệu chuẩn - TTC/PET chỉ mang tính tương đối)",
        "config": "configs/default.yaml",
        "calibrated": False,
    },
    "street": {
        "label": "Video đại lộ Kaggle (đã hiệu chuẩn từ vạch kẻ đường)",
        "config": "configs/street.yaml",
        "calibrated": True,
    },
    "mvti": {
        "label": "Giao lộ MVTI (camera hạ tầng, chưa hiệu chuẩn thực địa)",
        "config": "configs/mvti.yaml",
        "calibrated": False,
    },
}


@dataclass
class Job:
    job_id: str
    source: str
    preset: str
    created: float = field(default_factory=time.time)
    state: str = "queued"          # queued | running | done | error
    message: str = "Đang chờ"
    processed: int = 0
    total: int = 0
    fps: float = 0.0
    out_dir: str = ""
    error: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    #: True nếu ``source`` là file người dùng tải lên => xoá ngay sau khi xử lý.
    owned_upload: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id, "state": self.state, "message": self.message,
            "processed": self.processed, "total": self.total,
            "progress": round(self.processed / self.total, 3) if self.total else 0.0,
            "fps": round(self.fps, 1), "preset": self.preset,
            "preset_label": PRESETS.get(self.preset, {}).get("label", self.preset),
            "calibrated": PRESETS.get(self.preset, {}).get("calibrated", False),
            "error": self.error, "summary": self.summary,
        }


class JobManager:
    """Hàng đợi một-luồng: mỗi lúc chỉ chạy một video để không quá tải CPU."""

    def __init__(self, work_dir: str | Path = "data/jobs", max_seconds: float = 30.0,
                 max_mb: float = 150.0, root: str | Path = "."):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.max_seconds = max_seconds
        self.max_mb = max_mb
        self.root = Path(root)
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._busy = False
        self.job_ttl_hours = 24.0
        #: File tải lên nằm ở đây (KHÔNG ở /tmp) để ``saferoad purge`` quét được.
        self.incoming_dir = self.work_dir / "incoming"
        self.incoming_ttl_hours = 1.0
        # Upload sót từ lần chạy trước (máy chủ bị kill -9 giữa lúc nhận/xử lý file):
        # không job nào trong bộ nhớ còn giữ nó => xoá ngay khi khởi động.
        shutil.rmtree(self.incoming_dir, ignore_errors=True)
        self.incoming_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    def check_ready(self, preset: str) -> None:
        """Kiểm tra TRƯỚC khi chép file tải lên: preset hợp lệ và máy đang rảnh."""
        if preset not in PRESETS:
            raise ValueError(f"Cấu hình không hợp lệ: {preset}")
        if self._busy:
            raise RuntimeError("Đang có một video khác được xử lý, thử lại sau ít phút.")

    def new_upload_path(self, suffix: str) -> Path:
        """Đường dẫn file tải lên: tên ngẫu nhiên 128 bit trong ``incoming/``."""
        self.incoming_dir.mkdir(parents=True, exist_ok=True)
        return self.incoming_dir / f"{secrets.token_hex(16)}{suffix}"

    # ------------------------------------------------------------------ #
    def submit(self, video_path: str | Path, preset: str = "uncalibrated",
               owned_upload: bool = False) -> Job:
        """Đưa video vào hàng đợi. ``owned_upload=True``: file thuộc về job - mọi nhánh
        lỗi (preset sai, máy bận, không tạo được job) đều xoá file NGAY tại đây."""
        try:
            if preset not in PRESETS:
                raise ValueError(f"Cấu hình không hợp lệ: {preset}")
            with self._lock:
                if self._busy:
                    raise RuntimeError("Đang có một video khác được xử lý, thử lại sau ít phút.")
                self._busy = True
        except BaseException:
            if owned_upload:
                Path(video_path).unlink(missing_ok=True)
            raise
        try:
            jid = secrets.token_hex(16)                 # 128 bit, không đoán được
            self.purge_expired()
            job = Job(job_id=jid, source=str(video_path), preset=preset,
                      out_dir=str(self.work_dir / jid), owned_upload=owned_upload)
            Path(job.out_dir).mkdir(parents=True, exist_ok=True)
            self.jobs[jid] = job
            threading.Thread(target=self._run, args=(job,), daemon=True).start()
        except BaseException:
            with self._lock:
                self._busy = False
            if owned_upload:
                Path(video_path).unlink(missing_ok=True)
            raise
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def purge_expired(self, now: float | None = None) -> list[str]:
        """Xoá kết quả job quá ``job_ttl_hours`` (mặc định 24 giờ)."""
        now = time.time() if now is None else now
        gone: list[str] = []
        for jid, job in list(self.jobs.items()):
            if job.state in ("done", "error") and now - job.created > self.job_ttl_hours * 3600:
                shutil.rmtree(job.out_dir, ignore_errors=True)
                del self.jobs[jid]
                gone.append(jid)
        # Thư mục job còn sót từ lần chạy máy chủ trước (không còn trong bộ nhớ).
        for d in self.work_dir.iterdir() if self.work_dir.exists() else []:
            if d == self.incoming_dir:
                continue
            if d.is_dir() and d.name not in self.jobs and \
                    now - d.stat().st_mtime > self.job_ttl_hours * 3600:
                shutil.rmtree(d, ignore_errors=True)
                gone.append(d.name)
        # File tải lên mồ côi (không job nào đang dùng) quá incoming_ttl_hours.
        active = {Path(j.source).resolve() for j in self.jobs.values()
                  if j.owned_upload and j.state in ("queued", "running")}
        for f in self.incoming_dir.iterdir() if self.incoming_dir.exists() else []:
            if f.resolve() not in active and \
                    now - f.stat().st_mtime > self.incoming_ttl_hours * 3600:
                f.unlink(missing_ok=True)
                gone.append(f"incoming/{f.name}")
        return gone

    # ------------------------------------------------------------------ #
    def _run(self, job: Job) -> None:
        from ..pipeline.runner import Pipeline

        try:
            job.state = "running"
            cap = cv2.VideoCapture(job.source)
            if not cap.isOpened():
                raise RuntimeError("Không đọc được video - hãy dùng MP4 (H.264) hoặc MOV")
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            max_frames = int(self.max_seconds * fps)
            job.total = min(n, max_frames) if n > 0 else max_frames

            cfg_path = self.root / PRESETS[job.preset]["config"]
            cfg = Config.load(cfg_path)
            cfg.video.source = job.source
            cfg.video.max_frames = job.total
            cfg.video.write_overlay = True
            cfg.video.overlay_path = str(Path(job.out_dir) / "overlay_raw.mp4")
            cfg.output_dir = job.out_dir
            cfg.db_path = str(Path(job.out_dir) / "saferoad.db")
            # Video người dùng tải lên là video thật: luôn ẩn danh fail-safe,
            # bất kể preset ghi gì.
            cfg.privacy.enabled = True
            cfg.privacy.mode = "failsafe"
            cfg.privacy.allow_unblurred_output = False
            weights = self.root / cfg.detection.weights
            if not weights.exists():
                # Trọng số tinh chỉnh chưa được tải về - dùng YOLO11n gốc.
                weights = self.root / "models" / "yolo11n.pt"
            cfg.detection.weights = str(weights)
            cfg.behavior.model_path = str(self.root / cfg.behavior.model_path)
            # Video tải lên có độ phân giải khác video hiệu chuẩn thì homography
            # theo pixel không còn đúng - quay về xấp xỉ và báo rõ.
            if PRESETS[job.preset]["calibrated"]:
                fs = list(cfg.homography.frame_size or [])
                ref = (int(fs[0]), int(fs[1])) if fs else (w, h)
                if (w, h) != ref:
                    cfg.homography.image_points = []
                    cfg.homography.world_points = []
                    cfg.conflict.analysis_region_px = []
                    job.preset = "uncalibrated"
            job.message = "Đang chạy YOLO → theo vết → TTC/PET"

            pipe = Pipeline(cfg, write_db=False)
            t0 = time.perf_counter()

            def progress(done: int, total: int) -> None:
                job.processed = done
                el = time.perf_counter() - t0
                job.fps = done / el if el > 0 else 0.0

            pipe.on_progress = progress
            result = pipe.run(progress_every=0)
            Pipeline.export_json(result, Path(job.out_dir) / "results.json", cfg)
            job.message = "Đang chuyển mã video cho trình duyệt"
            final = Path(job.out_dir) / "overlay.mp4"
            self._transcode(Path(cfg.video.overlay_path), final)
            if final.exists() and result.privacy is not None:
                from ..privacy.anonymize import write_marker
                write_marker(final, cfg.privacy, result.privacy)
            # Bản trung gian không cần nữa.
            Path(cfg.video.overlay_path).unlink(missing_ok=True)
            Path(str(cfg.video.overlay_path) + ".privacy.json").unlink(missing_ok=True)
            s = result.summary()
            job.summary = {
                "n_frames": s["n_frames"], "n_tracks": s["n_tracks"],
                "total_events": s["total_events"], "processing_fps": s["processing_fps"],
                "event_funnel": s.get("event_funnel", {}), "detector": s.get("detector"),
            }
            job.processed = job.total
            job.state = "done"
            job.message = "Xong"
        except Exception as exc:  # pragma: no cover - phụ thuộc video người dùng
            log.exception("Job %s lỗi", job.job_id)
            job.state = "error"
            job.error = str(exc)
            job.message = "Lỗi"
            # Không để lại sản phẩm dở dang (video/JSON) dưới thư mục job lỗi.
            for name in ("overlay_raw.mp4", "overlay_raw.mp4.privacy.json", "overlay.mp4",
                         "overlay.mp4.privacy.json", "results.json"):
                (Path(job.out_dir) / name).unlink(missing_ok=True)
        finally:
            # Tối thiểu hoá lưu trữ: video gốc tải lên bị xoá NGAY, thành công hay lỗi.
            if job.owned_upload:
                Path(job.source).unlink(missing_ok=True)
            with self._lock:
                self._busy = False

    @staticmethod
    def _transcode(src: Path, dst: Path) -> None:
        """mp4v (OpenCV) → H.264 để thẻ <video> của trình duyệt phát được."""
        if not src.exists():
            return
        ff = shutil.which("ffmpeg")
        if ff is None:
            shutil.copy(src, dst)
            return
        subprocess.run([ff, "-v", "error", "-y", "-i", str(src), "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(dst)], check=False, timeout=600)
        if not dst.exists():
            shutil.copy(src, dst)

    def results_path(self, job_id: str) -> Path | None:
        job = self.jobs.get(job_id)
        if job is None or job.state != "done":
            return None
        return Path(job.out_dir) / "results.json"

    def video_path(self, job_id: str) -> Path | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        p = Path(job.out_dir) / "overlay.mp4"
        return p if p.exists() else None

    @staticmethod
    def presets() -> list[dict[str, Any]]:
        return [{"key": k, "label": v["label"], "calibrated": v["calibrated"]}
                for k, v in PRESETS.items()]


class UploadTooLarge(Exception):
    """File tải lên vượt giới hạn dung lượng."""


async def save_upload(file, dest: Path, max_bytes: float) -> int:
    """Chép file tải lên vào ``dest`` theo từng khối 1 MB.

    Vượt ``max_bytes`` (``UploadTooLarge``), người dùng ngắt kết nối, request bị huỷ
    (``CancelledError``) hay bất kỳ lỗi nào khác: phần đã ghi bị xoá trước khi lỗi
    được ném tiếp - không để lại byte nào của video gốc trên đĩa.
    """
    size = 0
    try:
        with open(dest, "wb") as fh:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    raise UploadTooLarge(f"File quá {max_bytes / (1 << 20):.0f} MB")
                fh.write(chunk)
    except BaseException:
        Path(dest).unlink(missing_ok=True)
        raise
    return size


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
