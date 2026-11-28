"""Pipeline end-to-end: video → detection → tracking → trajectory → conflict → risk.

Đây là khối "AI Processing" trong sơ đồ kiến trúc, ghép toàn bộ các module con
thành một luồng chạy liền mạch và đo thời gian từng bước để báo cáo latency.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..behavior.classifier import BehaviorClassifier, BehaviorResult
from ..config import Config
from ..conflict.detector import ConflictDetector
from ..detection.detector import BaseDetector, build_detector
from ..geometry.homography import GroundPlane, make_default_homography
from ..geometry.trajectory import TrajectoryProcessor
from ..privacy.anonymize import Anonymizer
from ..risk.riskmap import RiskMap
from ..risk.scoring import RiskScorer
from ..storage.db import EventStore
from ..tracking.bytetrack import ByteTracker
from ..types import ConflictEvent, Track
from ..utils.video import open_video_writer
from .overlay import OverlayRenderer

log = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Kết quả sau khi chạy hết một video."""

    events: list[ConflictEvent] = field(default_factory=list)
    tracks: dict[int, Track] = field(default_factory=dict)
    behaviors: dict[int, BehaviorResult] = field(default_factory=dict)
    n_frames: int = 0
    fps_source: float = 30.0
    duration: float = 0.0
    latency: dict[str, float] = field(default_factory=dict)
    processing_fps: float = 0.0
    frame_latency_median_ms: float = 0.0
    frame_latency_p95_ms: float = 0.0
    wall_seconds: float = 0.0
    risk_map: RiskMap | None = None
    session_id: int | None = None
    overlay_path: str | None = None
    # Tên lớp detector đã dùng. Cần để đọc đúng con số FPS: với ReplayDetector
    # (hộp dựng sẵn từ trình mô phỏng) thì FPS không bao gồm thời gian chạy YOLO.
    detector: str = ""
    homography_error: float | None = None
    #: Đối soát luồng sự kiện: episode mở / bị loại ở cổng nào / gộp / phát ra.
    funnel: dict = field(default_factory=dict)
    #: Thống kê ẩn danh (số vùng che, số frame fallback...) - None nếu tắt.
    privacy: dict | None = None
    #: Số frame / tổng thời gian chạy (gồm đọc + giải mã video).
    wall_fps: float = 0.0
    #: Trung vị thời gian đọc + giải mã một frame (ms) - KHÔNG nằm trong processing_fps.
    decode_ms_median: float = 0.0

    @property
    def severe_events(self) -> list[ConflictEvent]:
        return [e for e in self.events if e.ttc is not None and e.ttc < 1.5]

    @property
    def avg_risk(self) -> float:
        if not self.events:
            return 0.0
        return round(sum(e.risk_score for e in self.events) / len(self.events), 1)

    def summary(self) -> dict:
        by_type: dict[str, int] = {}
        for e in self.events:
            by_type[e.conflict_type.value] = by_type.get(e.conflict_type.value, 0) + 1
        return {
            "n_frames": self.n_frames,
            "duration_s": round(self.duration, 2),
            "fps_source": round(self.fps_source, 2),
            "processing_fps": round(self.processing_fps, 2),
            "frame_latency_median_ms": round(self.frame_latency_median_ms, 2),
            "frame_latency_p95_ms": round(self.frame_latency_p95_ms, 2),
            "wall_seconds": round(self.wall_seconds, 2),
            # processing_fps = 1000 / trung vị độ trễ xử lý một frame (detect →
            # overlay), KHÔNG gồm giải mã video. wall_fps = số frame / tổng thời
            # gian chạy, gồm cả giải mã và mọi lúc chờ: đây mới là tốc độ đầu-cuối.
            "wall_fps": round(self.wall_fps, 2),
            "decode_ms_median": round(self.decode_ms_median, 2),
            "total_events": len(self.events),
            "severe_events": len(self.severe_events),
            "avg_risk_score": self.avg_risk,
            "n_tracks": len(self.tracks),
            "by_type": by_type,
            "latency_ms": {k: round(v, 2) for k, v in self.latency.items()},
            "total_latency_ms": round(sum(self.latency.values()), 2),
            "homography_error_m": self.homography_error,
            "detector": self.detector,
            "event_funnel": self.funnel,
            "privacy": self.privacy,
        }


def check_calibration_frame(homo_cfg, width: int, height: int) -> None:
    """Từ chối chạy khi homography không khớp video (sai lặng lẽ là tệ nhất).

    * ``homography.frame_size`` có giá trị mà khác kích thước video => lỗi.
    * Không có ``frame_size``: chỉ cảnh báo nếu phần lớn điểm mốc nằm ngoài khung
      hình. Không báo lỗi vì điểm mốc nằm ngoài ảnh có thể hợp lệ (ví dụ camera
      mô phỏng chọn góc mặt đất ngoài vùng nhìn thấy).
    """
    if not homo_cfg.image_points or width <= 0 or height <= 0:
        return
    fs = list(getattr(homo_cfg, "frame_size", []) or [])
    if fs and (int(fs[0]), int(fs[1])) != (width, height):
        raise ValueError(
            f"Video {width}x{height} khác độ phân giải lúc hiệu chuẩn {fs[0]}x{fs[1]}: "
            "homography theo pixel sẽ sai. Dùng đúng video/camera đã hiệu chuẩn, "
            "hiệu chuẩn lại (saferoad calibrate), hoặc xoá mục homography để chạy chế độ xấp xỉ."
        )
    outside = [p for p in homo_cfg.image_points
               if not (0 <= p[0] <= width and 0 <= p[1] <= height)]
    if not fs and len(outside) * 2 > len(homo_cfg.image_points):
        log.warning("%d/%d điểm hiệu chuẩn nằm ngoài khung %dx%d - kiểm tra cấu hình có đúng "
                    "camera này không (nên khai báo homography.frame_size).",
                    len(outside), len(homo_cfg.image_points), width, height)


class Pipeline:
    """Bộ điều phối toàn bộ các khối xử lý.

    Cách dùng::

        pipe = Pipeline(cfg)
        result = pipe.run()
    """

    def __init__(
        self,
        cfg: Config,
        detector: BaseDetector | None = None,
        store: EventStore | None = None,
        write_db: bool = True,
        frameless: tuple[int, float, int, int] | None = None,
    ):
        self.cfg = cfg
        self.detector = detector
        self.store = store
        self.write_db = write_db
        #: ``(số_frame, fps, rộng, cao)``: chạy KHÔNG đọc video. Chỉ dùng được
        #: với detector phát lại hộp dựng sẵn (ReplayDetector) - khi đánh giá
        #: trên mô phỏng, giải mã 9.000 khung hình 1280×720 tốn thời gian hơn cả
        #: phần xử lý, trong khi detector không hề nhìn vào ảnh.
        self.frameless = frameless
        self._timings: dict[str, list[float]] = {}
        #: Bảng đối soát luồng sự kiện của lần chạy gần nhất.
        self.funnel: dict[str, int] = {}
        #: Gọi ``on_progress(số_frame_đã_xử_lý, tổng)`` mỗi 15 frame (demo web).
        self.on_progress = None

    # ------------------------------------------------------------------ #
    def _record(self, stage: str, dt: float) -> None:
        self._timings.setdefault(stage, []).append(dt * 1000.0)

    def run(self, progress_every: int = 150) -> PipelineResult:
        cfg = self.cfg
        video_path = cfg.video.source
        if self.frameless is not None:
            cap = _NullCapture(*self.frameless)
            if cfg.video.write_overlay or cfg.privacy.enabled:
                log.info("Chế độ không đọc video: tắt overlay và ẩn danh")
            cfg.video.write_overlay = False
            cfg.privacy.enabled = False
        else:
            cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(
                f"Không mở được video: {video_path}\n"
                f"Kiểm tra lại 'video.source' trong file cấu hình."
            )

        fps = cfg.video.fps_override or cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        log.info("Video %s: %dx%d @ %.2f FPS, %d frames", video_path, width, height, fps, n_total)
        if not math.isfinite(fps) or fps <= 0:
            cap.release()
            raise ValueError(f"Video {video_path}: FPS không hợp lệ ({fps}). "
                             "Đặt video.fps_override trong cấu hình.")
        check_calibration_frame(cfg.homography, width, height)

        # --- Khởi tạo các khối ------------------------------------------ #
        if self.detector is None:
            self.detector = build_detector(cfg.detection)

        homo_cfg = cfg.homography
        if not homo_cfg.image_points:
            log.info("Chưa có calibration - sinh homography xấp xỉ từ kích thước khung hình")
            homo_cfg = make_default_homography(
                width, height, camera_height_m=cfg.site.camera_height_m
            )
        ground = GroundPlane(homo_cfg, (width, height))
        ground.approximate = not cfg.homography.image_points
        traj = TrajectoryProcessor(ground, homo_cfg, cfg.tracking)
        tracker = ByteTracker(cfg.tracking)
        scorer = RiskScorer(cfg.risk)
        conflicts = ConflictDetector(cfg.conflict)
        behavior = BehaviorClassifier(cfg.behavior)
        # Mọi video ghi ra đĩa đều phải đã ẩn danh, trừ khi cấu hình nói rõ đây là
        # dữ liệu mô phỏng (allow_unblurred_output) - tránh quên bật --anonymize.
        # Cờ allow_unblurred_output chỉ có hiệu lực khi (1) detector là ReplayDetector
        # (bbox dựng sẵn từ trình mô phỏng) VÀ (2) video nguồn mang dấu mô phỏng có chữ
        # ký do trình mô phỏng ghi (F8). Thiếu một trong hai => coi là video thật => ẩn danh.
        from ..detection.detector import ReplayDetector
        from ..privacy.anonymize import is_synthetic
        synthetic_ok = bool(cfg.privacy.allow_unblurred_output
                            and isinstance(self.detector, ReplayDetector)
                            and isinstance(video_path, (str, Path))
                            and is_synthetic(video_path))
        if cfg.video.write_overlay and not cfg.privacy.enabled:
            if synthetic_ok:
                log.info("Xuất overlay KHÔNG ẩn danh (allow_unblurred_output - dữ liệu mô phỏng)")
            else:
                log.warning("Có ghi video overlay => tự bật ẩn danh (privacy.enabled=true)")
                cfg.privacy.enabled = True
        anonymizer = Anonymizer(cfg.privacy)
        self.anonymizer = anonymizer

        risk_map = RiskMap(cfg.risk, bounds=_ground_bounds(ground, width, height))

        overlay: OverlayRenderer | None = None
        writer: cv2.VideoWriter | None = None
        if cfg.video.write_overlay:
            Path(cfg.video.overlay_path).parent.mkdir(parents=True, exist_ok=True)
            overlay = OverlayRenderer(ground, cfg)
            writer, _codec = open_video_writer(
                cfg.video.overlay_path, fps / max(1, cfg.video.stride), (width, height)
            )

        store = self.store
        session_id = None
        if self.write_db:
            if store is None:
                store = EventStore(cfg.db_path)
            session_id = store.start_session(
                source=video_path, site=cfg.site.name, fps=fps, config=cfg.to_dict()
            )

        # --- Vòng lặp chính --------------------------------------------- #
        all_events: list[ConflictEvent] = []
        frame_idx = 0
        processed = 0
        wall_start = time.perf_counter()
        # Đo độ trễ TỪNG frame thay vì chia tổng thời gian chạy cho số frame.
        # Wall-clock tổng không phải là thước đo tốc độ xử lý: chỉ cần máy ngủ,
        # bị throttle nhiệt, hay một tiến trình khác giành CPU trong vài giây là
        # con số FPS tụt xuống mức vô nghĩa (đã gặp: 0.9 FPS khi máy sleep giữa
        # lúc đo, trong khi các cấu hình khác của cùng pipeline đạt 70-90).
        # Trung vị của độ trễ từng frame chịu được những gián đoạn đó - một
        # khoảng ngủ dài chỉ làm hỏng đúng một mẫu.
        frame_latencies: list[float] = []
        #: Thời gian đọc + giải mã từng frame (không nằm trong frame_latencies).
        decode_ms: list[float] = []
        completed = False

        if cfg.video.start_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, cfg.video.start_frame)
            frame_idx = cfg.video.start_frame

        try:
            while True:
                t_read = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                decode_ms.append((time.perf_counter() - t_read) * 1000.0)
                if cfg.video.max_frames and processed >= cfg.video.max_frames:
                    break
                if cfg.video.stride > 1 and (frame_idx % cfg.video.stride):
                    frame_idx += 1
                    continue

                t = frame_idx / fps
                frame_t0 = time.perf_counter()

                # 1. Detection
                t0 = time.perf_counter()
                try:
                    detections = self.detector.detect(frame, frame_idx)
                except Exception:
                    if not cfg.privacy.enabled:
                        raise
                    # Detector lỗi: KHÔNG được ghi frame chưa che. Anonymizer
                    # nhận None => che toàn khung; tracking coi như không thấy gì.
                    log.exception("Detector lỗi ở frame %d - che toàn khung", frame_idx)
                    detections = None
                raw_detections = detections
                detections = list(detections or [])
                # Lọc bbox quá nhỏ ở TẦNG NÀY (không chỉ trong YoloDetector) để
                # mọi detector đều chịu cùng một giới hạn. Đối tượng nhỏ hơn vài
                # trăm pixel vuông nằm quá xa camera: vị trí của chúng nhiễu tới
                # mức vận tốc ước lượng vô nghĩa, và TTC tính từ đó chỉ tạo báo
                # động giả.
                min_area = cfg.detection.min_box_area
                if min_area > 0:
                    detections = [d for d in detections if d.area >= min_area]
                self._record("detection", time.perf_counter() - t0)

                # 2. Ẩn danh (nếu bật) - làm ngay sau detection để mọi thứ ghi
                #    ra đĩa từ đây trở đi đều đã được ẩn danh.
                #    Dùng detection THÔ (trước bộ lọc min_box_area): xe/người ở
                #    xa quá nhỏ để tính TTC nhưng vẫn có thể lộ biển số/mặt.
                drop_frame = False
                if cfg.privacy.enabled:
                    t0 = time.perf_counter()
                    anon_frame = anonymizer.apply(frame, raw_detections)
                    if anon_frame is None:      # fallback="drop": không ghi frame này
                        drop_frame = True
                    else:
                        frame = anon_frame
                    self._record("privacy", time.perf_counter() - t0)

                # 3. Tracking
                t0 = time.perf_counter()
                tracks = tracker.update(detections, frame_idx, t)
                self._record("tracking", time.perf_counter() - t0)

                # 4. Trajectory + homography
                t0 = time.perf_counter()
                for tr in tracks:
                    traj.process(tr)
                self._record("trajectory", time.perf_counter() - t0)

                # 5. Conflict + risk
                t0 = time.perf_counter()
                events = conflicts.update(tracks, frame_idx, t, risk_scorer=scorer)
                self._record("conflict", time.perf_counter() - t0)

                if events:
                    all_events.extend(events)
                    risk_map.extend(events)
                    if store is not None:
                        store.add_events(events, session_id)

                # 6. Overlay
                if overlay is not None and writer is not None and not drop_frame:
                    t0 = time.perf_counter()
                    canvas = overlay.draw(
                        frame, tracks, events, conflicts, frame_idx, t, risk_map
                    )
                    writer.write(canvas)
                    self._record("overlay", time.perf_counter() - t0)

                if store is not None:
                    lat = sum(v[-1] for v in self._timings.values() if v)
                    store.add_frame_stat(frame_idx, t, len(tracks), len(events), lat)

                frame_latencies.append((time.perf_counter() - frame_t0) * 1000.0)

                frame_idx += 1
                processed += 1
                if self.on_progress is not None and processed % 15 == 0:
                    total = cfg.video.max_frames or n_total
                    self.on_progress(processed, total)
                if progress_every and processed % progress_every == 0:
                    recent = float(np.median(frame_latencies[-progress_every:]))
                    print(
                        f"  {processed} frames | {len(all_events)} near-miss "
                        f"| {1000.0 / max(recent, 1e-6):.1f} FPS xử lý",
                        flush=True,
                    )
            if processed == 0:
                # Video rỗng, hỏng, hoặc start_frame vượt quá độ dài: KHÔNG trả về
                # một kết quả "thành công" 0 sự kiện với FPS vô nghĩa.
                raise RuntimeError(
                    f"Không đọc được khung hình nào từ {video_path} "
                    f"(video rỗng/hỏng hoặc start_frame={cfg.video.start_frame} vượt độ dài)."
                )
            completed = True
        finally:
            cap.release()
            if writer is not None:
                writer.release()
                from ..privacy.anonymize import marker_path, write_marker
                if not completed:
                    # Dừng giữa chừng: file overlay dở dang không được mang dấu
                    # "đã ẩn danh hoàn tất" và không được để lại như kết quả.
                    Path(cfg.video.overlay_path).unlink(missing_ok=True)
                    marker_path(cfg.video.overlay_path).unlink(missing_ok=True)
                    log.warning("Pipeline dừng giữa chừng - đã xoá overlay dở dang %s",
                                cfg.video.overlay_path)
                elif cfg.privacy.enabled:
                    write_marker(cfg.video.overlay_path, cfg.privacy, anonymizer.stats)
                elif synthetic_ok:
                    # Dấu "mô phỏng" chỉ khi nguồn là dữ liệu phát lại từ bộ mô phỏng.
                    write_marker(cfg.video.overlay_path, cfg.privacy, synthetic=True)
            if store is not None and session_id is not None and not completed:
                store.finish_session(processed, status="failed")

        # Đóng nốt các episode xung đột còn dở khi video kết thúc - nếu không,
        # mọi tình huống đang diễn ra ở những giây cuối sẽ bị mất.
        tail_events = conflicts.flush(
            risk_scorer=scorer, now=(frame_idx - 1) / fps if processed else 0.0
        )
        if tail_events:
            all_events.extend(tail_events)
            risk_map.extend(tail_events)
            if store is not None:
                store.add_events(tail_events, session_id)

        wall = time.perf_counter() - wall_start
        med_ms = float(np.median(frame_latencies)) if frame_latencies else 0.0
        p95_ms = float(np.percentile(frame_latencies, 95)) if frame_latencies else 0.0

        self.funnel = conflicts.funnel.to_dict()

        # --- Hành vi (tính một lần trên toàn bộ track) ------------------- #
        behaviors = behavior.classify_all(list(tracker.all_tracks.values()))

        if store is not None:
            store.finish_session(processed, status="done")

        result = PipelineResult(
            events=all_events,
            tracks=dict(tracker.all_tracks),
            behaviors=behaviors,
            n_frames=processed,
            fps_source=fps,
            duration=processed * max(1, cfg.video.stride) / fps,
            latency={k: float(np.mean(v)) for k, v in self._timings.items() if v},
            processing_fps=1000.0 / med_ms if med_ms > 0 else 0.0,
            frame_latency_median_ms=med_ms,
            frame_latency_p95_ms=p95_ms,
            wall_seconds=wall,
            risk_map=risk_map,
            session_id=session_id,
            overlay_path=cfg.video.overlay_path if cfg.video.write_overlay else None,
            homography_error=ground.reprojection_error(),
            detector=getattr(self.detector, "name", type(self.detector).__name__),
            funnel=dict(self.funnel),
        )
        result.privacy = anonymizer.stats if cfg.privacy.enabled else None
        # Tốc độ đầu-cuối (gồm đọc/giải mã video, chờ I/O) - khác processing_fps
        # (trung vị độ trễ phần xử lý của một frame, KHÔNG gồm giải mã).
        result.wall_fps = processed / wall if wall > 0 else 0.0
        result.decode_ms_median = float(np.median(decode_ms)) if decode_ms else 0.0
        return result

    # ------------------------------------------------------------------ #
    @staticmethod
    def export_json(result: PipelineResult, path: str | Path, cfg: Config | None = None,
                    trace_s: float = 0.0) -> None:
        """Xuất kết quả ra JSON cho dashboard tĩnh và cho bước đánh giá.

        ``trace_s`` > 0: kèm theo mỗi sự kiện đoạn quỹ đạo của hai track trong
        ±``trace_s`` giây quanh đỉnh (thời gian, bbox, điểm neo, toạ độ mặt đất,
        vận tốc, điểm tin cậy) - đủ để truy nguyên một cảnh báo sai / bỏ sót mà
        không cần chạy lại video (góp ý mục 5).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        events = [e.to_dict() for e in result.events]
        if trace_s > 0:
            for e, d in zip(result.events, events):
                d["trace"] = {
                    str(tid): [
                        {"t": round(s.t, 3), "frame": s.frame_idx,
                         "bbox": [round(v, 1) for v in s.bbox],
                         "anchor": [round(v, 1) for v in s.anchor],
                         "ground": [round(v, 3) for v in s.ground],
                         "velocity": [round(v, 3) for v in s.velocity],
                         "score": round(float(s.score), 3)}
                        for s in result.tracks[tid].history if abs(s.t - e.t) <= trace_s
                    ] if tid in result.tracks else None
                    for tid in (e.track_a, e.track_b)
                }
        payload = {
            "summary": result.summary(),
            "site": cfg.site.name if cfg else "",
            "events": events,
            "behaviors": [b.to_dict() for b in result.behaviors.values() if b.is_risky],
            "risk_map": result.risk_map.to_payload() if result.risk_map else None,
            "timeline": _timeline(result),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )


class _NullCapture:
    """Thay ``cv2.VideoCapture`` khi chạy không đọc video (xem ``frameless``)."""

    def __init__(self, n_frames: int, fps: float, width: int, height: int):
        self.n = int(n_frames)
        self.fps = float(fps)
        self.w = int(width)
        self.h = int(height)
        self.i = 0

    def isOpened(self) -> bool:  # noqa: N802 - giữ đúng tên API của OpenCV
        return True

    def get(self, prop: int) -> float:
        return {
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_WIDTH: float(self.w),
            cv2.CAP_PROP_FRAME_HEIGHT: float(self.h),
            cv2.CAP_PROP_FRAME_COUNT: float(self.n),
        }.get(prop, 0.0)

    def set(self, prop: int, value: float) -> bool:
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.i = int(value)
        return True

    def read(self):
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, None

    def release(self) -> None:
        pass


def _ground_bounds(
    ground: GroundPlane,
    width: int,
    height: int,
    max_extent: float = 120.0,
    skip_top: float = 0.30,
) -> tuple[float, float, float, float]:
    """Biên vùng mặt đất hợp lý cho Risk Map, suy từ khung hình camera.

    Hai điều chỉnh cần thiết
    ------------------------
    * **Bỏ phần trên khung hình** - các điểm ảnh gần đường chân trời chiếu xuống
      mặt đất ở khoảng cách gần như vô hạn (tia nhìn gần song song mặt đất). Lấy
      nguyên bốn góc ảnh sẽ cho ra một vùng rộng hàng trăm mét mà 99% là trống,
      khiến bản đồ nhiệt co lại thành một chấm nhỏ ở góc.
    * **Chặn kích thước tối đa** - thêm một lớp bảo vệ cho trường hợp camera đặt
      rất thoải hoặc homography chưa chuẩn.
    """
    ys = np.linspace(height * skip_top, height - 1, 6)
    xs = np.linspace(0, width - 1, 6)
    grid = np.array([[x, y] for y in ys for x in xs], dtype=np.float32)
    pts = ground.to_ground_batch(grid)

    # Bỏ các điểm chiếu ra quá xa (tia gần song song mặt đất).
    finite = pts[np.isfinite(pts).all(axis=1)]
    if len(finite) == 0:
        return (-40.0, 0.0, 40.0, 80.0)

    cx, cy = float(np.median(finite[:, 0])), float(np.median(finite[:, 1]))
    keep = finite[
        (np.abs(finite[:, 0] - cx) <= max_extent)
        & (np.abs(finite[:, 1] - cy) <= max_extent)
    ]
    if len(keep) < 4:
        keep = finite

    pad = 4.0
    return (
        float(keep[:, 0].min()) - pad, float(keep[:, 1].min()) - pad,
        float(keep[:, 0].max()) + pad, float(keep[:, 1].max()) + pad,
    )


def _timeline(result: PipelineResult, bins: int = 48) -> list[dict]:
    """Chuỗi số near-miss theo thời gian, cho biểu đồ trên dashboard."""
    if not result.events or result.duration <= 0:
        return []
    width = result.duration / bins
    counts = [0] * bins
    severe = [0] * bins
    for e in result.events:
        b = min(bins - 1, int(e.t / width))
        counts[b] += 1
        if e.ttc is not None and e.ttc < 1.5:
            severe[b] += 1
    return [
        {"t": round(i * width, 1), "count": counts[i], "severe": severe[i]}
        for i in range(bins)
    ]
