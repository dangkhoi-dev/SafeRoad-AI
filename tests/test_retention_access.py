"""Tối thiểu hoá lưu trữ, phân quyền video và cam kết không xử phạt cá nhân."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pytest

from saferoad.config import Config, PrivacyConfig
from saferoad.dashboard.access import (
    FORBIDDEN_FOR_ALL, PERMISSIONS, AccessControl, add_user, hash_token, revoke_user,
)
from saferoad.privacy.anonymize import write_marker
from saferoad.storage.retention import RetentionPolicy, RetentionRule, purge

SRC = Path(__file__).resolve().parents[1] / "src" / "saferoad"


def _touch(p: Path, age_h: float, now: float, data: bytes = b"x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    t = now - age_h * 3600
    os.utime(p, (t, t))
    return p


# --------------------------------------------------------------------------- #
class TestRetention:
    def _policy(self, root: Path) -> RetentionPolicy:
        return RetentionPolicy(root=str(root), db_max_age_days=0, rules=[
            RetentionRule("raw_upload", ["data/jobs/*/upload.*"], 1),
            RetentionRule("anonymized_video", ["data/outputs/**/*_anon.mp4"], 720),
        ], exempt=["data/outputs/keep_anon.mp4"])

    def test_expired_deleted_fresh_kept(self, tmp_path):
        now = time.time()
        old = _touch(tmp_path / "data/jobs/a/upload.mp4", 2, now)
        new = _touch(tmp_path / "data/jobs/b/upload.mp4", 0.2, now)
        vid_old = _touch(tmp_path / "data/outputs/x/c_anon.mp4", 800, now)
        vid_new = _touch(tmp_path / "data/outputs/x/d_anon.mp4", 10, now)
        rep = purge(self._policy(tmp_path), now=now)
        assert not old.exists() and not vid_old.exists()
        assert new.exists() and vid_new.exists()
        assert {e["rule"] for e in rep["deleted"]} == {"raw_upload", "anonymized_video"}
        log = (tmp_path / "data/outputs/privacy_audit.jsonl").read_text(encoding="utf-8")
        assert log.count('"delete"') == 2

    def test_dry_run_deletes_nothing(self, tmp_path):
        now = time.time()
        old = _touch(tmp_path / "data/jobs/a/upload.mp4", 5, now)
        rep = purge(self._policy(tmp_path), now=now, dry_run=True)
        assert old.exists() and len(rep["deleted"]) == 1
        assert rep["deleted"][0]["action"] == "would_delete"

    def test_exempt_kept(self, tmp_path):
        now = time.time()
        keep = _touch(tmp_path / "data/outputs/keep_anon.mp4", 9999, now)
        purge(self._policy(tmp_path), now=now)
        assert keep.exists()

    def test_symlink_outside_root_not_followed(self, tmp_path):
        now = time.time()
        outside = _touch(tmp_path.parent / f"{tmp_path.name}_outside.mp4", 99, now)
        link = tmp_path / "data/jobs/z/upload.mp4"
        link.parent.mkdir(parents=True)
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("Hệ thống không cho tạo symlink")
        rep = purge(self._policy(tmp_path), now=now)
        assert outside.exists()
        assert str(link) in rep["skipped_unsafe"]
        outside.unlink()

    def test_db_sessions_purged(self, tmp_path):
        from saferoad.storage.db import EventStore

        db = tmp_path / "data/outputs/saferoad.db"
        store = EventStore(db)
        store.start_session("cam1")
        pol = RetentionPolicy(root=str(tmp_path), rules=[], db_max_age_days=30,
                              db_paths=["data/outputs/saferoad.db"])
        assert purge(pol, now=time.time())["db_sessions_deleted"] == 0
        assert purge(pol, now=time.time() + 40 * 86400)["db_sessions_deleted"] == 1
        assert store.latest_session() is None

    def test_repo_policy_file_loads(self):
        root = Path(__file__).resolve().parents[1]
        pol = RetentionPolicy.load(root / "configs" / "retention.yaml")
        names = {r.name for r in pol.rules}
        assert {"raw_upload", "job_outputs", "raw_capture", "anonymized_video"} <= names
        raw = next(r for r in pol.rules if r.name == "raw_upload")
        assert raw.max_age_hours <= 1

    def test_job_upload_deleted_after_processing(self, tmp_path):
        from saferoad.dashboard.jobs import Job, JobManager

        up_dir = tmp_path / "up"
        up_dir.mkdir()
        up = up_dir / "upload.mp4"
        up.write_bytes(b"not a video")                  # làm job lỗi ngay
        jm = JobManager(work_dir=tmp_path / "jobs", root=tmp_path)
        job = Job(job_id="j1", source=str(up), preset="uncalibrated",
                  out_dir=str(tmp_path / "jobs/j1"), owned_upload=True)
        jm.jobs["j1"] = job
        jm._run(job)                                    # chạy đồng bộ
        assert job.state == "error"
        assert not up.exists()                          # lỗi vẫn phải xoá video gốc

    def test_job_ttl(self, tmp_path):
        from saferoad.dashboard.jobs import Job, JobManager

        jm = JobManager(work_dir=tmp_path / "jobs", root=tmp_path)
        d = tmp_path / "jobs/old"
        d.mkdir(parents=True)
        jm.jobs["old"] = Job(job_id="old", source="", preset="uncalibrated",
                             out_dir=str(d), state="done", created=time.time() - 30 * 3600)
        assert "old" in jm.purge_expired()
        assert not d.exists()


# --------------------------------------------------------------------------- #
@pytest.fixture()
def client(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from saferoad.dashboard.server import create_app

    monkeypatch.chdir(tmp_path)
    out = tmp_path / "data/outputs"
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps({
        "summary": {"total_events": 1}, "events": [
            {"event_id": "e1", "t": 1.0, "track_a": 1, "track_b": 2, "conflict_type": "crossing",
             "risk_score": 50}], "risk_map": None, "timeline": [], "behaviors": []}),
        encoding="utf-8")
    anon_vid = out / "overlay.mp4"
    anon_vid.write_bytes(b"anon")
    write_marker(anon_vid, PrivacyConfig(enabled=True))
    raw_vid = tmp_path / "raw.mp4"
    raw_vid.write_bytes(b"raw-not-anonymized")
    with open(out / "review_candidates_cam.csv", "w", encoding="utf-8") as fh:
        fh.write(f"candidate_id,t_s,video\nc1,1.0,{raw_vid}\n")

    users = tmp_path / "users.json"
    tokens = {r: add_user(users, f"u_{r}", r) for r in ("viewer", "reviewer", "admin")}
    acl = AccessControl(users, tmp_path / "access.jsonl")
    cfg = Config()
    cfg.output_dir = str(out)
    app = create_app(cfg, results_path=str(out / "results.json"), video_path=str(anon_vid),
                     access=acl)
    c = TestClient(app)
    c.tokens = tokens
    c.raw_vid = raw_vid
    c.acl_log = tmp_path / "access.jsonl"
    return c


def _h(tok):
    return {"Authorization": f"Bearer {tok}"}


class TestAccessControl:
    def test_public_sees_aggregates_but_not_video(self, client):
        assert client.get("/api/summary").status_code == 200
        assert client.get("/api/events").status_code == 200
        assert client.get("/api/summary").json()["has_video"] is False
        assert client.get("/api/video").status_code == 401
        assert client.get("/api/review").status_code == 401

    def test_public_sees_synthetic_demo_video(self, client, tmp_path):
        # Video minh hoạ mô phỏng (không có người thật) phải xem được trên bản demo
        # công khai - hồi quy: v2.1 chặn cả docs/assets/demo_overlay.mp4.
        from fastapi.testclient import TestClient

        from saferoad.dashboard.server import create_app
        sim = tmp_path / "sim.mp4"
        sim.write_bytes(b"simulated")
        write_marker(sim, PrivacyConfig(), synthetic=True)
        cfg = Config()
        cfg.output_dir = str(tmp_path / "data/outputs")
        app = create_app(cfg, results_path=str(tmp_path / "data/outputs/results.json"),
                         video_path=str(sim), access=AccessControl(None, tmp_path / "a.jsonl"))
        c = TestClient(app)
        assert c.get("/api/summary").json()["has_video"] is True
        assert c.get("/api/video").status_code == 200

    def test_bad_token_rejected_and_logged(self, client):
        assert client.get("/api/summary", headers=_h("sai")).status_code == 401
        assert '"deny"' in client.acl_log.read_text(encoding="utf-8")

    def test_viewer_sees_anonymized_video_only(self, client):
        h = _h(client.tokens["viewer"])
        assert client.get("/api/video", headers=h).status_code == 200
        assert client.get("/api/review", headers=h).status_code == 403
        assert client.post("/api/admin/purge", headers=h).status_code == 403
        log = client.acl_log.read_text(encoding="utf-8")
        assert '"user": "u_viewer"' in log and '"action": "video"' in log

    def test_raw_video_never_served_even_to_admin(self, client):
        h = _h(client.tokens["admin"])
        r = client.get("/api/review/cam", headers=h)
        assert r.status_code == 200
        assert r.json()["video"] == ""                     # không có bản ẩn danh
        assert all("video" not in row for row in r.json()["rows"])   # không lộ đường dẫn
        assert client.get("/api/review/cam/video", headers=h).status_code == 403

    def test_review_uses_anonymized_sibling(self, client):
        anon = client.raw_vid.with_name("raw_anon.mp4")
        anon.write_bytes(b"anon copy")
        write_marker(anon, PrivacyConfig(enabled=True))
        h = _h(client.tokens["reviewer"])
        assert client.get("/api/review/cam", headers=h).json()["video"]
        assert client.get("/api/review/cam/video", headers=h).status_code == 200

    def test_cookie_login_flow(self, client):
        r = client.post("/api/login", json={"token": client.tokens["reviewer"]})
        assert r.status_code == 200 and r.json()["role"] == "reviewer"
        assert "httponly" in r.headers["set-cookie"].lower()
        assert client.get("/api/whoami").json()["role"] == "reviewer"
        client.post("/api/logout")
        client.cookies.clear()
        assert client.get("/api/whoami").json()["role"] == "public"

    def test_admin_audit_and_purge(self, client):
        h = _h(client.tokens["admin"])
        client.get("/api/video", headers=h)
        assert client.get("/api/admin/audit", headers=h).json()["entries"]
        rep = client.post("/api/admin/purge?dry_run=true", headers=h).json()
        assert rep["dry_run"] is True

    def test_tokens_stored_hashed_only(self, tmp_path):
        users = tmp_path / "u.json"
        tok = add_user(users, "khoi", "reviewer")
        text = users.read_text(encoding="utf-8")
        assert tok not in text and hash_token(tok) in text
        acl = AccessControl(users, tmp_path / "l.jsonl")
        assert acl.authenticate(tok).role == "reviewer"
        assert revoke_user(users, "khoi")
        os.utime(users, (time.time() + 5, time.time() + 5))
        assert acl.authenticate(tok) is None             # thu hồi có hiệu lực ngay

    def test_anonymous_cannot_be_admin(self, tmp_path):
        with pytest.raises(ValueError):
            AccessControl(None, tmp_path / "l", anonymous_role="admin")


# --------------------------------------------------------------------------- #
class TestNoIndividualEnforcement:
    """Cam kết: hệ thống KHÔNG nhận dạng cá nhân và KHÔNG phục vụ xử phạt."""

    BANNED_IMPORTS = re.compile(
        r"^\s*(import|from)\s+(easyocr|pytesseract|paddleocr|face_recognition|insightface|"
        r"deepface|fast_alpr|openalpr)\b", re.M)

    def test_no_ocr_or_face_recognition_in_codebase(self):
        hits = [str(p) for p in SRC.rglob("*.py") if self.BANNED_IMPORTS.search(p.read_text(
            encoding="utf-8"))]
        assert hits == []

    def test_no_role_has_identity_permissions(self):
        for role, perms in PERMISSIONS.items():
            assert not (perms & FORBIDDEN_FOR_ALL), role

    def test_event_record_has_no_identity_fields(self):
        from dataclasses import fields

        from saferoad.types import ConflictEvent
        names = {f.name for f in fields(ConflictEvent)}
        assert not names & {"plate", "plate_text", "face", "face_crop", "person_id",
                            "owner", "image", "crop"}

    def test_no_api_route_for_identity(self, client):
        paths = {r.path for r in client.app.routes}
        assert not any(re.search(r"plate|face|identify|violation|fine|phat", p) for p in paths)
