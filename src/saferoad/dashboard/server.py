"""Dashboard web - FastAPI backend cho SafeRoad AI.

Phục vụ hai nguồn dữ liệu:

* ``results.json`` do pipeline xuất ra (chế độ phát lại - dùng cho demo và cho
  hồ sơ dự thi, không cần chạy lại pipeline);
* SQLite ``saferoad.db`` (chế độ trực tiếp - dashboard đọc trong khi pipeline
  vẫn đang ghi, nhờ SQLite ở chế độ WAL).

Frontend là **một file HTML tĩnh** duy nhất, không build tool, không CDN - mở
được cả khi máy không có mạng, điều quan trọng khi demo tại hội trường thi.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..config import Config
from ..privacy.anonymize import is_servable, is_synthetic
from ..privacy.public_view import public_summary, public_view
from ..storage.db import EventStore
from .access import COOKIE, AccessControl, Principal

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


class DataSource:
    """Nguồn dữ liệu cho dashboard, ưu tiên JSON rồi mới tới database."""

    def __init__(self, results_path: str | None, db_path: str | None):
        self.results_path = Path(results_path) if results_path else None
        self.db_path = Path(db_path) if db_path else None
        self._cache: dict[str, Any] | None = None
        self._mtime: float = 0.0
        # Các endpoint chạy song song trong threadpool: khoá để file chỉ nạp một lần.
        self._lock = threading.Lock()

    def payload(self) -> dict[str, Any]:
        """Trả về toàn bộ dữ liệu, có cache theo thời gian sửa file."""
        if self.results_path and self.results_path.exists():
            with self._lock:
                mtime = self.results_path.stat().st_mtime
                if self._cache is None or mtime != self._mtime:
                    self._cache = json.loads(self.results_path.read_text(encoding="utf-8"))
                    self._mtime = mtime
                    log.info("Đã nạp %s", self.results_path)
            return self._cache

        if self.db_path and self.db_path.exists():
            store = EventStore(self.db_path)
            session = store.latest_session()
            sid = session["id"] if session else None
            events = store.load_events(sid)
            summary = store.summary(sid)
            return {
                "summary": {
                    "total_events": summary["total_events"],
                    "severe_events": summary["severe_events"],
                    "avg_risk_score": summary["avg_risk_score"],
                    "by_type": summary["by_type"],
                    "n_frames": session["total_frames"] if session else 0,
                    "duration_s": 0,
                    "processing_fps": 0,
                    "latency_ms": {},
                    "total_latency_ms": 0,
                    "n_tracks": 0,
                },
                "site": session["site"] if session else "",
                "events": [e.to_dict() for e in events],
                "behaviors": [],
                "risk_map": None,
                "timeline": [],
            }

        raise HTTPException(
            status_code=404,
            detail="Chưa có dữ liệu. Chạy 'saferoad run' trước khi mở dashboard.",
        )



# MPEG-4 Part 2 (mp4v - codec mặc định của cv2.VideoWriter) và MJPEG: Chrome/Edge
# không phát được trong thẻ <video>. Video MVTI do prepare-real ghi ra thuộc loại này.
_NOT_BROWSER = {"mp4v", "fmp4", "xvid", "divx", "dx50", "mpg4", "mjpg"}
_web_lock = threading.Lock()


def browser_video(vid: Path) -> Path:
    """Bản H.264 của video gốc để trình duyệt phát được, tạo một lần cạnh file gốc.

    Không ghi đè video gốc: pipeline đọc khung hình từ file gốc, chuyển mã có
    mất mát sẽ làm số đo lệch đi. Bản ``<tên>_web.mp4`` chỉ dùng để xem. Giữ đủ
    khung hình và nhịp 30 fps nên cột t (s) trong danh sách rà soát vẫn khớp;
    khung khoá mỗi 1 s để tua chính xác. Không có ffmpeg thì trả lại file gốc.
    """
    web = vid.with_name(vid.stem + "_web.mp4")
    # Bản _web chỉ được dùng khi chính nó mang dấu hợp lệ (dẫn xuất từ file đã kiểm).
    # Trước v2.3 file <tên>_anon_web.mp4 được phát mà không kiểm dấu (E2): ai đặt
    # một video gốc vào đúng tên đó là dashboard phát.
    src_ok = is_servable(vid)
    if web.exists() and web.stat().st_mtime >= vid.stat().st_mtime and (
            not src_ok or is_servable(web)):
        return web if src_ok else vid
    import cv2

    cap = cv2.VideoCapture(str(vid))
    tag = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    codec = "".join(chr((tag >> 8 * i) & 0xFF) for i in range(4)).lower()
    ff = shutil.which("ffmpeg")
    if codec not in _NOT_BROWSER or ff is None:
        if ff is None and codec in _NOT_BROWSER:
            log.warning("Video %s dùng codec %s, trình duyệt không phát được; cài ffmpeg để "
                        "dashboard tự chuyển sang H.264, hoặc mở bằng VLC.", vid, codec)
        return vid
    with _web_lock:
        if web.exists():
            return web
        tmp = web.with_name(web.stem + ".part.mp4")
        log.info("Chuyển %s (%s) sang H.264 để xem trên trình duyệt...", vid.name, codec)
        subprocess.run([ff, "-v", "error", "-y", "-i", str(vid), "-an", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "23", "-g", "30", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(tmp)], check=False, timeout=900)
        if tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(web)
            if src_ok:
                _derived_marker(vid, web)
                if not is_servable(web):
                    return vid
            return web
    return vid


def _derived_marker(src: Path, derived: Path) -> None:
    """Dấu cho bản chuyển mã: cùng loại và nguồn với file gốc đã kiểm, ký lại."""
    from ..privacy.marker import build_meta, write_marker_meta

    meta = json.loads((src.with_name(src.name + ".privacy.json")).read_text(encoding="utf-8"))
    kind = meta.get("kind") or ("synthetic" if meta.get("synthetic") else "anonymized")
    write_marker_meta(derived, build_meta(derived, kind, meta.get("source", "anonymizer"), {
        "derived_from": {"file": src.name, "sha256": meta.get("sha256"),
                         "transform": "ffmpeg libx264 (chỉ đổi codec để trình duyệt phát)"},
        "stats": meta.get("stats", {})}))

def create_app(
    cfg: Config,
    results_path: str | None = None,
    video_path: str | None = None,
    demo: bool = False,
    sample_video: str | None = None,
    access: AccessControl | None = None,
) -> FastAPI:
    """Tạo ứng dụng FastAPI phục vụ dashboard.

    ``demo=True`` bật chức năng tải video lên và chạy pipeline thật (bản demo
    trực tuyến). ``sample_video`` là video mẫu cho nút "Chạy video mẫu".
    """
    import csv
    import os

    from .jobs import JobManager, UploadTooLarge, save_upload

    from ..privacy.marker import cached_status, use_ephemeral_signer

    app = FastAPI(title="SafeRoad AI Dashboard", version="2.3.0")
    acl = access or AccessControl.from_env()
    # Video của các lượt chạy thử phải ký được dấu ngay trong tiến trình này (F8).
    # Máy có configs/marker_signing.key thì dùng khoá đó, không thì khoá tạm.
    use_ephemeral_signer()

    # ----------------------------- Phân quyền --------------------------- #
    def current(request: Request) -> Principal:
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        token = token or request.cookies.get(COOKIE)
        who = acl.authenticate(token)
        if who is None:
            acl.log(acl.anonymous, "auth", request.url.path, False,
                    request.client.host if request.client else "", "token sai")
            raise HTTPException(status_code=401, detail="Token không hợp lệ")
        return who

    def need(perm: str):
        def dep(request: Request, who: Principal = Depends(current)) -> Principal:
            if not who.can(perm):
                acl.log(who, perm, request.url.path, False,
                        request.client.host if request.client else "")
                raise HTTPException(
                    status_code=403 if who.user != "anonymous" else 401,
                    detail=f"Vai trò '{who.role}' không có quyền '{perm}'")
            return who
        return dep

    def serve_video(path: Path, who: Principal, request: Request, **kw):
        """Chỉ phát video đã ẩn danh (hoặc mô phỏng) có dấu khớp SHA-256."""
        ip = request.client.host if request.client else ""
        status = cached_status(path)
        if not status.ok:
            acl.log(who, "video", str(path.name), False, ip, f"dấu không hợp lệ: {status.reason}")
            raise HTTPException(
                status_code=403,
                detail="Video chưa được ẩn danh nên không được phát. Chạy "
                       "'saferoad anonymize --source <video> --out <tên>_anon.mp4' trước.")
        acl.log(who, "video", str(path.name), True, ip)
        return FileResponse(path, **kw)
    default_source = DataSource(results_path, cfg.db_path)
    video = Path(video_path) if video_path else None
    out_dir = Path(cfg.output_dir)
    jobs = JobManager(work_dir=os.environ.get("SAFEROAD_JOBS_DIR", "data/jobs"),
                      max_seconds=float(os.environ.get("SAFEROAD_MAX_SECONDS", "30")))
    sources: dict[str, DataSource] = {}
    sample = sample_video or os.environ.get("SAFEROAD_SAMPLE_VIDEO")
    # Video mẫu nằm trong gói deploy nên phải là video đã che hoặc mô phỏng có dấu
    # hợp lệ (F9) - video gốc chưa che không được dùng làm mẫu công khai.
    if demo and sample and Path(sample).exists() and not cached_status(sample).ok:
        log.warning("Bỏ video mẫu %s: %s", sample, cached_status(sample).reason)
        sample = None
    sample_preset = os.environ.get("SAFEROAD_SAMPLE_PRESET", "street")

    def src(job: str = "") -> DataSource:
        if not job:
            return default_source
        path = jobs.results_path(job)
        if path is None:
            raise HTTPException(status_code=404, detail="Job chưa xong hoặc không tồn tại")
        if job not in sources:
            sources[job] = DataSource(str(path), None)
        return sources[job]

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # ------------------------------------------------------------------ #
    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        html = STATIC_DIR / "index.html"
        if not html.exists():
            raise HTTPException(status_code=500, detail="Thiếu file giao diện index.html")
        text = html.read_text(encoding="utf-8")
        flags = {"demo": demo, "sample": bool(sample and Path(sample).exists())}
        return text.replace("<script>", f"<script>window.SAFEROAD_FLAGS={json.dumps(flags)};</script>\n<script>", 1)

    # ------------------------- Đăng nhập / quản trị -------------------- #
    @app.post("/api/login")
    def api_login(request: Request, payload: dict) -> JSONResponse:
        token = str(payload.get("token", ""))
        who = acl.authenticate(token) if token else None
        ip = request.client.host if request.client else ""
        if who is None or who.user == "anonymous":
            acl.log(acl.anonymous, "login", "/api/login", False, ip)
            raise HTTPException(status_code=401, detail="Token không hợp lệ")
        acl.log(who, "login", "/api/login", True, ip)
        resp = JSONResponse({"user": who.user, "role": who.role})
        resp.set_cookie(COOKIE, token, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https", max_age=8 * 3600)
        return resp

    @app.post("/api/logout")
    def api_logout() -> JSONResponse:
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE)
        return resp

    @app.get("/api/whoami")
    def api_whoami(who: Principal = Depends(current)) -> JSONResponse:
        from .access import PERMISSIONS
        return JSONResponse({"user": who.user, "role": who.role,
                             "permissions": sorted(PERMISSIONS.get(who.role, set()))})

    @app.get("/api/admin/audit")
    def api_audit(request: Request, n: int = 200,
                  who: Principal = Depends(need("audit"))) -> JSONResponse:
        acl.log(who, "audit", "/api/admin/audit", True,
                request.client.host if request.client else "")
        lines: list[dict] = []
        for log_path in (acl.audit_log, out_dir / "privacy_audit.jsonl"):
            if log_path.exists():
                for ln in log_path.read_text(encoding="utf-8").splitlines()[-n:]:
                    try:
                        lines.append({"log": log_path.name, **json.loads(ln)})
                    except ValueError:
                        continue
        return JSONResponse({"entries": lines[-n:]})

    @app.post("/api/admin/purge")
    def api_purge(request: Request, dry_run: bool = True,
                  who: Principal = Depends(need("purge"))) -> JSONResponse:
        from ..storage.retention import RetentionPolicy, purge
        pol_path = Path(os.environ.get("SAFEROAD_RETENTION", "configs/retention.yaml"))
        policy = RetentionPolicy.load(pol_path) if pol_path.exists() else RetentionPolicy.default()
        rep = purge(policy, dry_run=dry_run)
        acl.log(who, "purge", str(pol_path), True,
                request.client.host if request.client else "",
                f"dry_run={dry_run} n={len(rep['deleted'])}")
        return JSONResponse(rep)

    # ------------------------------------------------------------------ #
    def detailed(job: str, who: Principal) -> bool:
        """Chi tiết từng sự kiện: viewer trở lên, hoặc người giữ mã job của chính mình.

        Người chưa đăng nhập chỉ thấy số liệu gộp ô lưới / 15 phút, k ≥ 5 (F10).
        """
        return bool(job) or who.can("events")

    @app.get("/api/summary")
    def api_summary(job: str = "",
                    who: Principal = Depends(need("aggregate"))) -> JSONResponse:
        data = src(job).payload()
        detail = detailed(job, who)
        if job:
            has_video = jobs.video_path(job) is not None
        else:
            has_video = bool(video and video.exists() and (
                who.can("video_anonymized") or is_synthetic(video)))
        return JSONResponse({
            "summary": data.get("summary", {}) if detail else public_summary(data.get("summary", {})),
            "restricted": not detail,
            "site": data.get("site", cfg.site.name),
            "site_short": cfg.site.short_name,
            "thresholds": {
                "ttc": cfg.conflict.ttc_threshold,
                "pet": cfg.conflict.pet_threshold,
                "severe_ttc": 1.5,
            },
            "has_video": has_video,
            "job": job or None,
            "user": {"name": who.user, "role": who.role},
        })

    @app.get("/api/events")
    def api_events(limit: int = 500, min_risk: float = 0.0, kind: str = "",
                   job: str = "", who: Principal = Depends(need("aggregate"))) -> JSONResponse:
        """Danh sách sự kiện, mới nhất trước; lọc theo mức rủi ro và kiểu.

        Người chưa đăng nhập: không có danh sách, chỉ bảng gộp ô lưới / 15 phút (F10).
        """
        if not detailed(job, who):
            return JSONResponse({"events": [], "count": 0, "restricted": True,
                                 "public": public_view(src(job).payload())})
        events = src(job).payload().get("events", [])
        if min_risk > 0:
            events = [e for e in events if e.get("risk_score", 0) >= min_risk]
        if kind:
            events = [e for e in events if e.get("conflict_type") == kind]
        events = sorted(events, key=lambda e: e.get("t", 0), reverse=True)[:limit]
        return JSONResponse({"events": events, "count": len(events)})

    @app.get("/api/event/{event_id}")
    def api_event(event_id: str, job: str = "",
                  who: Principal = Depends(need("aggregate"))) -> JSONResponse:
        if not detailed(job, who):
            raise HTTPException(status_code=401 if who.user == "anonymous" else 403,
                                detail="Cần đăng nhập vai trò viewer trở lên để xem từng sự kiện")
        for e in src(job).payload().get("events", []):
            if e.get("event_id") == event_id:
                return JSONResponse(e)
        raise HTTPException(status_code=404, detail=f"Không tìm thấy sự kiện {event_id}")

    @app.get("/api/riskmap")
    def api_riskmap(job: str = "", who: Principal = Depends(need("aggregate"))) -> JSONResponse:
        payload = src(job).payload()
        rm = payload.get("risk_map")
        if not rm:
            return JSONResponse({"cells": [], "hotspots": [], "bounds": None})
        if not detailed(job, who):
            return JSONResponse({**public_view(payload)["risk_map"], "restricted": True})
        return JSONResponse(rm)

    @app.get("/api/timeline")
    def api_timeline(job: str = "", who: Principal = Depends(need("aggregate"))) -> JSONResponse:
        payload = src(job).payload()
        if not detailed(job, who):
            pv = public_view(payload)
            return JSONResponse({"timeline": pv["timeline"], "restricted": True,
                                 "window_s": pv["window_s"], "k": pv["k"]})
        return JSONResponse({"timeline": payload.get("timeline", [])})

    @app.get("/api/behaviors")
    def api_behaviors(job: str = "", who: Principal = Depends(need("aggregate"))) -> JSONResponse:
        # Bảng theo từng xe chỉ dành cho người đăng nhập; công khai: số đếm theo loại.
        payload = src(job).payload()
        if not detailed(job, who):
            return JSONResponse({"behaviors": [], "restricted": True,
                                 "counts": public_view(payload)["behavior_counts"]})
        return JSONResponse({"behaviors": payload.get("behaviors", [])})

    @app.get("/api/evaluation")
    def api_evaluation(_w: Principal = Depends(need("aggregate"))) -> JSONResponse:
        """Kết quả đánh giá: mô phỏng, lưới điều kiện, dữ liệu thật, hiệu chuẩn."""
        def read(name: str):
            path = out_dir / name
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

        main = read("evaluation.json")
        if main is None:
            return JSONResponse({"available": False})
        return JSONResponse({
            "available": True, **main,
            "grid": read("evaluation_grid.json"),
            "real": {k: v for k, v in (
                ("street", read("evaluation_street.json")),
                ("street_pretrained_test", read("evaluation_street_pretrained_test.json")),
                ("street_finetuned_test", read("evaluation_street_finetuned_test.json")),
                ("mvti", read("evaluation_real.json")),
                ("mvti_pretrained_test", read("evaluation_mvti_pretrained_test.json")),
                ("mvti_finetuned_test", read("evaluation_mvti_finetuned_test.json")),
            ) if v is not None},
            "calibration_street": read("calibration_street.json"),
        })

    @app.get("/api/video")
    def api_video(request: Request, job: str = "", who: Principal = Depends(current)):
        # Video của một job: mã job (ngẫu nhiên, chỉ người tải lên biết) là quyền
        # xem video ĐÃ CHE của chính job đó. Video chung: cần vai trò viewer trở lên.
        # Video mô phỏng (dấu synthetic hợp lệ, không có người thật) thì ai cũng xem
        # được - đó là video minh hoạ của bản demo công khai.
        if not job and not who.can("video_anonymized") and not (
                video and video.exists() and is_synthetic(video)):
            acl.log(who, "video_anonymized", "/api/video", False,
                    request.client.host if request.client else "")
            raise HTTPException(status_code=401 if who.user == "anonymous" else 403,
                                detail="Cần đăng nhập vai trò viewer trở lên để xem video")
        path = jobs.video_path(job) if job else video
        if not path or not Path(path).exists():
            raise HTTPException(status_code=404, detail="Chưa có video overlay")
        kind = {".webm": "video/webm", ".mp4": "video/mp4",
                ".mov": "video/quicktime"}.get(Path(path).suffix.lower(), "video/mp4")
        return serve_video(Path(path), who, request, media_type=kind)

    # ---------------------- Chạy thử trên video tải lên ----------------- #
    @app.get("/api/presets")
    def api_presets(_w: Principal = Depends(need("aggregate"))) -> JSONResponse:
        return JSONResponse({"presets": JobManager.presets(), "demo": demo,
                             "max_seconds": jobs.max_seconds,
                             "sample": bool(sample and Path(sample).exists())})

    @app.post("/api/jobs")
    async def api_jobs(file: UploadFile = File(...), preset: str = Form("uncalibrated")):
        if not demo:
            raise HTTPException(status_code=403, detail="Chức năng chạy thử chỉ bật khi chạy với --demo")
        suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
        if suffix not in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
            raise HTTPException(status_code=400, detail="Chỉ nhận video MP4/MOV/AVI/MKV/WEBM")
        # Kiểm preset và máy rảnh TRƯỚC khi chép file của người dùng ra đĩa.
        try:
            jobs.check_ready(preset)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        # File nằm trong data/jobs/incoming/ (purge quét được), tên ngẫu nhiên 128 bit.
        # Mọi nhánh không giao file cho job (quá cỡ, ngắt kết nối, máy vừa bận) đều xoá.
        tmp = jobs.new_upload_path(suffix)
        handed_over = False
        try:
            await save_upload(file, tmp, jobs.max_mb * (1 << 20))
            job = jobs.submit(tmp, preset, owned_upload=True)
            handed_over = True
        except UploadTooLarge as exc:
            raise HTTPException(status_code=413, detail=str(exc))
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        finally:
            if not handed_over:
                tmp.unlink(missing_ok=True)
        return JSONResponse(job.to_dict())

    @app.post("/api/jobs/sample")
    def api_jobs_sample(preset: str = Form("")):
        if not demo:
            raise HTTPException(status_code=403, detail="Chức năng chạy thử chỉ bật khi chạy với --demo")
        if not sample or not Path(sample).exists():
            raise HTTPException(status_code=404, detail="Máy chủ chưa có video mẫu")
        try:
            job = jobs.submit(sample, preset or sample_preset)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return JSONResponse(job.to_dict())

    @app.get("/api/jobs/{job_id}")
    def api_job(job_id: str) -> JSONResponse:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Không có job này")
        return JSONResponse(job.to_dict())

    # ----------------------------- Rà soát nhãn ------------------------- #
    def _servable_review_video(vid: Path) -> Path | None:
        """Video gốc trong CSV hoặc bản ``<tên>_anon.mp4`` cạnh nó, nếu đã ẩn danh."""
        for cand in (vid, vid.with_name(vid.stem + "_anon.mp4")):
            if cand.exists() and is_servable(cand):
                return cand
        return None

    @app.get("/api/review")
    def api_review_list(_w: Principal = Depends(need("review"))) -> JSONResponse:
        # Bỏ các danh sách rỗng (đoạn video không có cảnh báo nào) - không có gì để gán.
        names = sorted(p.stem.replace("review_candidates_", "")
                       for p in out_dir.glob("review_candidates_*.csv")
                       if len(p.read_text(encoding="utf-8-sig").strip().splitlines()) > 1)
        return JSONResponse({"datasets": names})

    @app.get("/api/review/{name}")
    def api_review(name: str, job: str = "",
                   _w: Principal = Depends(need("review"))) -> JSONResponse:
        if name == "job":
            events = src(job).payload().get("events", [])
            rows = [{"candidate_id": e["event_id"], "source": "system", "t_s": e["t"],
                     "track_a": e["track_a"], "track_b": e["track_b"],
                     "ttc_s": e.get("ttc"), "pet_s": e.get("pet"),
                     "pet_status": e.get("pet_status", ""), "contact": e.get("contact", ""),
                     "type": e.get("conflict_type")} for e in sorted(events, key=lambda e: e["t"])]
            return JSONResponse({"rows": rows, "video": f"/api/video?job={job}"})
        path = out_dir / f"review_candidates_{name}.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Không có danh sách rà soát này")
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        vid = rows[0].get("video") if rows else ""
        url = ""
        anon = _servable_review_video(Path(vid)) if vid else None
        for r in rows:
            r.pop("video", None)       # không lộ đường dẫn file gốc ra trình duyệt
        if anon is not None:
            vid = str(anon)
            # Gắn phiên bản theo file thật sẽ phát: trình duyệt từng lưu đệm bản mp4v
            # không phát được thì đổi URL là bỏ qua bản đệm cũ.
            st = browser_video(Path(vid)).stat()
            url = f"/api/review/{name}/video?v={int(st.st_mtime)}-{st.st_size}"
        return JSONResponse({"rows": rows, "video": url})

    @app.get("/api/review/{name}/video")
    def api_review_video(name: str, request: Request,
                         who: Principal = Depends(need("review"))):
        path = out_dir / f"review_candidates_{name}.csv"
        if not path.exists():
            raise HTTPException(status_code=404)
        with open(path, newline="", encoding="utf-8-sig") as fh:
            first = next(csv.DictReader(fh), None)
        vid = Path(first["video"]) if first and first.get("video") else None
        if vid is None or not vid.exists():
            raise HTTPException(status_code=404, detail="Video gốc không có trên máy chủ này")
        anon = _servable_review_video(vid)
        if anon is None:
            return serve_video(vid, who, request)      # ném 403 + ghi nhật ký
        acl.log(who, "video", anon.name, True, request.client.host if request.client else "")
        return FileResponse(browser_video(anon), media_type="video/mp4",
                            headers={"Cache-Control": "no-store"})

    @app.post("/api/review/{name}")
    async def api_review_save(name: str, payload: dict, request: Request,
                              who: Principal = Depends(need("review"))) -> JSONResponse:
        reviewer = "".join(ch for ch in str(payload.get("reviewer", "")) if ch.isalnum() or ch in "-_")
        if not reviewer:
            raise HTTPException(status_code=400, detail="Cần tên người rà soát")
        labels = payload.get("labels", {})
        path = out_dir / f"labels_{name}_{reviewer}.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["candidate_id", "label", "reviewer", "note"])
            for cid, lab in sorted(labels.items()):
                w.writerow([cid, lab.get("label", ""), reviewer, lab.get("note", "")])
        acl.log(who, "review_save", path.name, True,
                request.client.host if request.client else "", f"n={len(labels)}")
        return JSONResponse({"saved": str(path), "n": len(labels)})

    return app
