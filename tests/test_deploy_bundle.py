"""F9 / E6: gói deploy (Hugging Face, Modal, Docker, trang tĩnh) chỉ chứa file được phép.

Bản đánh giá v2.2: script deploy chép cả ``configs/`` (access_users.json), mọi kết
quả JSON/CSV, ảnh đường phố thật trong docs/assets và video mẫu chưa che, rồi đẩy
lên một Space CÔNG KHAI. Các ca dưới cài sẵn từng loại file nhạy cảm vào một thư
mục dự án giả và khẳng định không file nào lọt vào gói.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from saferoad.config import PrivacyConfig
from saferoad.privacy import marker
from saferoad.privacy.anonymize import write_marker

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclass cần module có trong sys.modules
    spec.loader.exec_module(mod)
    return mod


db = _load("deploy_bundle")


def _fake_root(tmp_path: Path, overlay_kind: str = "synthetic") -> Path:
    root = tmp_path / "proj"
    for rel in ["src/saferoad/__init__.py", "pyproject.toml", "README.md", "Dockerfile",
                ".dockerignore", "scripts/download_assets.py", "models/behavior_clf.joblib",
                "configs/default.yaml", "configs/retention.yaml", "data/outputs/results.json",
                "data/outputs/evaluation.json"]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}" if rel.endswith(".json") else "x", encoding="utf-8")
    # Những thứ KHÔNG được lọt vào gói:
    planted = {
        "configs/access_users.json": '{"users": [{"user": "a", "role": "admin"}]}',
        "configs/marker_signing.key": "00" * 32,
        "data/outputs/access_audit.jsonl": '{"ip": "1.2.3.4"}',
        "data/outputs/privacy_audit.jsonl": '{"ip": "1.2.3.4"}',
        "data/outputs/labels_street_hung.csv": "candidate_id,label,reviewer",
        "data/outputs/review_candidates_street.csv": "candidate_id,video\nC1,data/processed/x.mp4",
        "data/outputs/archive_v1/results.json": "{}",
        "data/outputs/saferoad.db": "sqlite",
        "data/raw/own-footage/input-001.MOV": "raw",
        "data/processed/street/street.mp4": "raw",
        "data/jobs/incoming/abc.mp4": "raw upload",
        "docs/assets/calib_street.jpg": "real frame",
        "data/samples/demo_sample.mp4": "raw sample without marker",
    }
    for rel, text in planted.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    ov = root / "docs/assets/demo_overlay.mp4"
    ov.write_bytes(b"overlay video bytes")
    write_marker(ov, PrivacyConfig(), synthetic=(overlay_kind == "synthetic"))
    return root


def _files(work: Path) -> set[str]:
    return {str(p.relative_to(work)).replace("\\", "/") for p in work.rglob("*") if p.is_file()}


class TestBundle:
    def test_public_bundle_has_only_allowed_files(self, tmp_path):
        root = _fake_root(tmp_path)
        work = tmp_path / "bundle"
        rep = db.build_bundle(root, work, public=True)
        files = _files(work)
        for bad in ["configs/access_users.json", "configs/marker_signing.key",
                    "data/outputs/access_audit.jsonl", "data/outputs/labels_street_hung.csv",
                    "data/outputs/review_candidates_street.csv", "data/outputs/saferoad.db",
                    "docs/assets/calib_street.jpg", "data/samples/demo_sample.mp4"]:
            assert bad not in files, bad
        assert not any(f.startswith(("data/raw", "data/processed", "data/jobs",
                                     "data/outputs/archive")) for f in files)
        assert "docs/assets/demo_overlay.mp4" in files
        assert "docs/assets/demo_overlay.mp4.privacy.json" in files
        assert "configs/default.yaml" in files and "data/outputs/results.json" in files
        assert any(r == "data/samples/demo_sample.mp4" for r, _ in rep.skipped)
        assert db.scan_bundle(work, public=True) == []

    def test_public_bundle_refuses_real_anonymized_video(self, tmp_path):
        # Video thật đã che vẫn là dữ liệu cá nhân: không vào kho git công khai.
        root = _fake_root(tmp_path, overlay_kind="anonymized")
        rep = db.build_bundle(root, tmp_path / "pub", public=True)
        assert "docs/assets/demo_overlay.mp4" not in _files(tmp_path / "pub")
        assert any("mô phỏng" in why for _, why in rep.skipped)
        # Gói riêng tư (Space private) thì được mang video đã che có dấu hợp lệ.
        db.build_bundle(root, tmp_path / "priv", public=False)
        assert "docs/assets/demo_overlay.mp4" in _files(tmp_path / "priv")

    def test_forged_marker_video_skipped(self, tmp_path):
        root = _fake_root(tmp_path)
        ov = root / "docs/assets/demo_overlay.mp4"
        meta = json.loads(marker.marker_path(ov).read_text(encoding="utf-8"))
        meta["sig"] = "00" * 64
        marker.marker_path(ov).write_text(json.dumps(meta), encoding="utf-8")
        db.build_bundle(root, tmp_path / "b", public=True)
        assert "docs/assets/demo_overlay.mp4" not in _files(tmp_path / "b")

    def test_scan_catches_files_added_after_build(self, tmp_path):
        root = _fake_root(tmp_path)
        work = tmp_path / "bundle"
        db.build_bundle(root, work, public=True)
        (work / "configs" / "access_users.json").write_text("{}", encoding="utf-8")
        (work / "data" / "outputs" / "access_audit.jsonl").write_text("{}", encoding="utf-8")
        (work / "data" / "samples" / "demo_sample.mp4").write_bytes(b"raw")
        (work / "docs" / "assets" / "frame.jpg").write_bytes(b"jpg")
        problems = "\n".join(db.scan_bundle(work, public=True))
        for name in ["access_users.json", "access_audit.jsonl", "demo_sample.mp4", "frame.jpg"]:
            assert name in problems

    def test_rebuild_removes_stale_files_but_keeps_git(self, tmp_path):
        root = _fake_root(tmp_path)
        work = tmp_path / "bundle"
        (work / ".git").mkdir(parents=True)
        (work / "configs").mkdir()
        (work / "configs" / "access_users.json").write_text("{}", encoding="utf-8")
        db.build_bundle(root, work, public=True)
        assert (work / ".git").is_dir()
        assert not (work / "configs" / "access_users.json").exists()

    def test_real_project_public_bundle_is_clean(self, tmp_path, monkeypatch):
        # Gói dựng từ chính dự án này: mọi video trong gói phải có dấu mô phỏng hợp lệ
        # (theo file tin cậy THẬT của dự án, không phải khoá tạm của bộ test).
        monkeypatch.setenv("SAFEROAD_MARKER_TRUST", str(ROOT / "configs" / "privacy_trust.yaml"))
        marker.reset()
        work = tmp_path / "bundle"
        db.build_bundle(ROOT, work, public=True)
        assert db.scan_bundle(work, public=True) == []
        files = _files(work)
        assert not any(f.endswith((".jsonl", ".csv", ".key", ".jpg", ".png")) for f in files
                       if not f.startswith("src/"))
        assert not any(f.startswith("configs/") and not f.endswith(".yaml") for f in files)


class TestServerOutputsList:
    def test_every_file_server_reads_is_in_bundle_list(self):
        src = (ROOT / "src/saferoad/dashboard/server.py").read_text(encoding="utf-8")
        reads = set(re.findall(r'read\("([a-z_]+\.json)"\)', src))
        assert reads and reads <= set(db.SERVER_OUTPUTS)


class TestDockerignore:
    def _lines(self):
        return [ln.strip() for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8")
                .splitlines() if ln.strip() and not ln.strip().startswith("#")]

    def test_is_allowlist(self):
        lines = self._lines()
        assert lines[0] == "*"

    def test_allowlist_opens_only_bundle_files(self):
        allowed = {ln[1:].rstrip("/") for ln in self._lines() if ln.startswith("!")}
        expected = (set(db.CODE) | set(db.MODELS) | {"configs/*.yaml", "data/samples/.gitkeep",
                    "data/outputs/results.json", "data/outputs/evaluation*.json",
                    "data/outputs/calibration_street.json"}
                    | set(db.VIDEOS) | {v + ".privacy.json" for v in db.VIDEOS})
        expected.discard(".dockerignore")
        assert allowed <= expected, allowed - expected
        for out in db.SERVER_OUTPUTS:
            assert any(Path(out).match(Path(pat).name) for pat in allowed
                       if pat.startswith("data/outputs/")), out

    def test_reexcludes_secrets(self):
        lines = self._lines()
        for pat in ["configs/access_users*.json", "**/*.jsonl", "**/*.key"]:
            assert pat in lines
            # Dòng cấm phải nằm SAU mọi dòng mở (Docker: dòng sau cùng thắng).
            assert lines.index(pat) > max(i for i, ln in enumerate(lines) if ln.startswith("!"))


class TestDeployScripts:
    def test_hf_space_private_by_default(self):
        src = (ROOT / "scripts/deploy_hf_space.py").read_text(encoding="utf-8")
        assert '"private": False' not in src
        assert "def ensure_space(space: str, token: str, private: bool = True)" in src
        assert "private=not args.public" in src
        assert "scan_bundle(stage" in src and "build_bundle(ROOT, stage" in src
        # Không còn tự chép cả thư mục configs hay video mẫu chưa kiểm dấu.
        assert '"configs"' not in src and "demo_sample.mp4" not in src.split('"""', 2)[2]

    def test_modal_mounts_only_scanned_bundle(self):
        src = (ROOT / "scripts/deploy_modal.py").read_text(encoding="utf-8")
        assert "ROOT /" not in src.split("image = (", 1)[1]
        assert "build_bundle(ROOT, BUNDLE, public=True)" in src
        assert "scan_bundle(BUNDLE, public=True)" in src


@pytest.mark.skipif(shutil.which("node") is None, reason="cần Node để dựng trang tĩnh")
class TestStaticSite:
    @pytest.fixture(autouse=True)
    def _mp(self, monkeypatch):
        self.mp = monkeypatch

    def _site_root(self, tmp_path, kind: str, trust: bool = True) -> Path:
        root = tmp_path / "site_root"
        (root / "scripts").mkdir(parents=True)
        shutil.copy2(ROOT / "scripts/build_static_site.mjs", root / "scripts")
        (root / "configs").mkdir()
        shutil.copy2(ROOT / "configs/synthetic.yaml", root / "configs")
        (root / "data/outputs").mkdir(parents=True)
        (root / "data/outputs/results.json").write_text(
            json.dumps({"summary": {}, "events": [], "behaviors": []}), encoding="utf-8")
        idx = root / "src/saferoad/dashboard/static"
        idx.mkdir(parents=True)
        shutil.copy2(ROOT / "src/saferoad/dashboard/static/index.html", idx)
        # Khoá thật của "nhóm" trong dự án giả: file tin cậy nằm trong configs/.
        self.mp.setenv("SAFEROAD_MARKER_KEY_FILE", str(tmp_path / "k.key"))
        self.mp.setenv("SAFEROAD_MARKER_TRUST", str(root / "configs/privacy_trust.yaml"))
        marker.init_key("thử", trust=(root / "configs/privacy_trust.yaml") if trust
                        else tmp_path / "other_trust.yaml")
        v = root / "docs/assets/demo_overlay.mp4"
        v.parent.mkdir(parents=True)
        v.write_bytes(b"overlay")
        write_marker(v, PrivacyConfig(), synthetic=(kind == "synthetic"))
        return root

    def _build(self, root):
        r = subprocess.run(["node", str(root / "scripts/build_static_site.mjs"), "site"],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        return json.loads((root / "site/data/summary.json").read_text(encoding="utf-8"))

    def test_signed_synthetic_video_exported(self, tmp_path):
        root = self._site_root(tmp_path, "synthetic")
        assert self._build(root)["has_video"] is True
        assert (root / "site/data/video.mp4").exists()

    def test_real_anonymized_video_not_exported(self, tmp_path):
        root = self._site_root(tmp_path, "anonymized")
        assert self._build(root)["has_video"] is False
        assert not (root / "site/data/video.mp4").exists()

    def test_untrusted_key_not_exported(self, tmp_path):
        root = self._site_root(tmp_path, "synthetic", trust=False)
        assert self._build(root)["has_video"] is False

    def test_tampered_marker_not_exported(self, tmp_path):
        root = self._site_root(tmp_path, "synthetic")
        v = root / "docs/assets/demo_overlay.mp4"
        v.write_bytes(b"swapped raw video")
        assert self._build(root)["has_video"] is False
