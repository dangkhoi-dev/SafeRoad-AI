"""D1 - mọi nhánh của POST /api/jobs không để lại byte nào của video gốc.

Nhánh: preset sai, máy bận, file quá cỡ, ngắt kết nối giữa chừng, request bị huỷ,
pipeline lỗi, máy chủ bị kill -9 (file mồ côi khi khởi động lại), file mồ côi quá hạn.
Sau mỗi nhánh quét thư mục làm việc và thư mục tạm của hệ thống, so khớp băm SHA-256
của nội dung đã tải lên.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
import time
from pathlib import Path

import pytest

from saferoad.dashboard.jobs import Job, JobManager, UploadTooLarge, save_upload

PAYLOAD = b"SAFEROAD-UPLOAD-" + os.urandom(64) * 4096          # ~256 KB, duy nhất


def _leftovers(*roots: Path) -> list[Path]:
    """Mọi file trong ``roots`` có nội dung là (một phần đầu của) video đã tải lên."""
    head = PAYLOAD[:4096]
    full = hashlib.sha256(PAYLOAD).hexdigest()
    hits = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            try:
                if not p.is_file() or p.stat().st_size == 0:
                    continue
                data = p.read_bytes()
            except OSError:
                continue
            if data.startswith(head) or hashlib.sha256(data).hexdigest() == full:
                hits.append(p)
    return hits


def _sys_tmp_saferoad() -> list[Path]:
    return [p for p in Path(tempfile.gettempdir()).glob("saferoad_*")]


class FakeUpload:
    """Giả lập UploadFile: trả từng khối, có thể ngắt giữa chừng."""

    def __init__(self, data: bytes, fail_after: int | None = None, exc=ConnectionResetError):
        self.data, self.pos, self.fail_after, self.exc = data, 0, fail_after, exc
        self.chunks = 0

    async def read(self, n: int) -> bytes:
        if self.fail_after is not None and self.chunks >= self.fail_after:
            raise self.exc("client disconnected")
        out = self.data[self.pos:self.pos + n]
        self.pos += len(out)
        self.chunks += 1
        return out


@pytest.fixture()
def jm(tmp_path):
    return JobManager(work_dir=tmp_path / "data/jobs", root=tmp_path)


class TestSaveUpload:
    def test_too_large_leaves_nothing(self, jm, tmp_path):
        dest = jm.new_upload_path(".mp4")
        with pytest.raises(UploadTooLarge):
            asyncio.run(save_upload(FakeUpload(PAYLOAD * 8), dest, max_bytes=1 << 20))
        assert not dest.exists() and _leftovers(tmp_path) == []

    def test_disconnect_midway_leaves_nothing(self, jm, tmp_path):
        dest = jm.new_upload_path(".mp4")
        big = PAYLOAD * 16                                   # > 1 khối
        with pytest.raises(ConnectionResetError):
            asyncio.run(save_upload(FakeUpload(big, fail_after=2), dest, max_bytes=1 << 30))
        assert not dest.exists() and _leftovers(tmp_path) == []

    def test_cancelled_request_leaves_nothing(self, jm, tmp_path):
        dest = jm.new_upload_path(".mp4")
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(save_upload(FakeUpload(PAYLOAD * 16, fail_after=1,
                                               exc=asyncio.CancelledError),
                                    dest, max_bytes=1 << 30))
        assert not dest.exists() and _leftovers(tmp_path) == []

    def test_upload_goes_to_incoming_not_system_tmp(self, jm):
        dest = jm.new_upload_path(".mp4")
        assert dest.parent == jm.incoming_dir
        assert len(dest.stem) == 32                          # 128 bit


class TestSubmitBranches:
    def test_bad_preset_deletes_owned_upload(self, jm, tmp_path):
        up = jm.new_upload_path(".mp4")
        up.write_bytes(PAYLOAD)
        with pytest.raises(ValueError):
            jm.submit(up, "khong-co", owned_upload=True)
        assert _leftovers(tmp_path) == []

    def test_busy_deletes_owned_upload(self, jm, tmp_path):
        jm._busy = True
        up = jm.new_upload_path(".mp4")
        up.write_bytes(PAYLOAD)
        with pytest.raises(RuntimeError):
            jm.submit(up, "uncalibrated", owned_upload=True)
        assert _leftovers(tmp_path) == []

    def test_sample_video_never_deleted(self, jm, tmp_path):
        sample = tmp_path / "sample.mp4"
        sample.write_bytes(PAYLOAD)
        jm._busy = True
        with pytest.raises(RuntimeError):
            jm.submit(sample, "uncalibrated")                # owned_upload=False
        assert sample.exists()

    def test_pipeline_error_deletes_upload(self, jm, tmp_path):
        up = jm.new_upload_path(".mp4")
        up.write_bytes(PAYLOAD)                              # không phải video => lỗi
        job = jm.submit(up, "uncalibrated", owned_upload=True)
        for _ in range(200):
            if job.state in ("done", "error"):
                break
            time.sleep(0.05)
        assert job.state == "error"
        time.sleep(0.05)
        assert _leftovers(tmp_path) == [] and not jm._busy

    def test_job_id_is_128_bit(self, jm, tmp_path):
        up = jm.new_upload_path(".mp4")
        up.write_bytes(b"x")
        job = jm.submit(up, "uncalibrated", owned_upload=True)
        assert len(job.job_id) == 32


class TestOrphans:
    def test_restart_after_kill9_clears_incoming(self, tmp_path):
        jm = JobManager(work_dir=tmp_path / "data/jobs", root=tmp_path)
        up = jm.new_upload_path(".mov")
        up.write_bytes(PAYLOAD)                              # máy chủ "chết" ở đây
        JobManager(work_dir=tmp_path / "data/jobs", root=tmp_path)   # khởi động lại
        assert _leftovers(tmp_path) == []

    def test_purge_expired_removes_old_orphan(self, jm, tmp_path):
        up = jm.new_upload_path(".mp4")
        up.write_bytes(PAYLOAD)
        old = time.time() - 2 * 3600
        os.utime(up, (old, old))
        assert any(g.startswith("incoming/") for g in jm.purge_expired())
        assert _leftovers(tmp_path) == []

    def test_retention_policy_covers_incoming(self, tmp_path):
        from saferoad.storage.retention import RetentionPolicy, purge

        root = Path(__file__).resolve().parents[1]
        pol = RetentionPolicy.load(root / "configs/retention.yaml")
        pol.root = str(tmp_path)
        f = tmp_path / "data/jobs/incoming/abc.mp4"
        f.parent.mkdir(parents=True)
        f.write_bytes(PAYLOAD)
        old = time.time() - 2 * 3600
        os.utime(f, (old, old))
        purge(pol, dry_run=False)
        assert not f.exists()


# --------------------------------------------------------------------------- #
@pytest.fixture()
def app_client(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from saferoad.config import Config
    from saferoad.dashboard.server import create_app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SAFEROAD_JOBS_DIR", str(tmp_path / "data/jobs"))
    cfg = Config()
    cfg.output_dir = str(tmp_path / "data/outputs")
    Path(cfg.output_dir).mkdir(parents=True)
    app = create_app(cfg, demo=True)
    return TestClient(app), app


def _jobs_of(app) -> JobManager:
    """JobManager bên trong app (giữ trong closure của endpoint /api/jobs)."""
    for route in app.routes:
        ep = getattr(route, "endpoint", None)
        if ep is not None and getattr(ep, "__name__", "") == "api_jobs":
            for cell in ep.__closure__ or ():
                if isinstance(cell.cell_contents, JobManager):
                    return cell.cell_contents
    raise AssertionError("không tìm thấy JobManager")


class TestHttpBranches:
    def _post(self, c, preset="uncalibrated", data=PAYLOAD):
        return c.post("/api/jobs", files={"file": ("clip.mp4", data, "video/mp4")},
                      data={"preset": preset})

    def test_bad_preset_400_nothing_left(self, app_client, tmp_path):
        c, _ = app_client
        before = set(_sys_tmp_saferoad())
        r = self._post(c, preset="khong-co")
        assert r.status_code == 400
        assert _leftovers(tmp_path) == [] and set(_sys_tmp_saferoad()) == before

    def test_too_large_413_nothing_left(self, app_client, tmp_path):
        c, app = app_client
        _jobs_of(app).max_mb = 0.1
        r = self._post(c, data=PAYLOAD * 2)                  # ~512 KB > 0,1 MB
        assert r.status_code == 413
        assert _leftovers(tmp_path) == []

    def test_busy_409_nothing_left(self, app_client, tmp_path):
        c, app = app_client
        _jobs_of(app)._busy = True
        r = self._post(c)
        assert r.status_code == 409
        assert _leftovers(tmp_path) == []
