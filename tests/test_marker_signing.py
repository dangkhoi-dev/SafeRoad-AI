"""F8: dấu .privacy.json phải có chữ ký của khoá tin cậy, dấu mô phỏng chỉ do
trình mô phỏng ghi, và mọi trường hợp bất thường đều bị từ chối (fail-closed)."""

from __future__ import annotations

import json

import pytest

from saferoad.cli import main as cli_main
from saferoad.config import PrivacyConfig
from saferoad.privacy import marker
from saferoad.privacy.anonymize import (is_anonymized, is_servable, is_synthetic,
                                        marker_path, write_marker)


def _video(tmp_path, name="a.mp4", data=b"masked-bytes"):
    v = tmp_path / name
    v.write_bytes(data)
    return v


def _meta(v):
    return json.loads(marker_path(v).read_text(encoding="utf-8"))


def _rewrite(v, **changes):
    meta = _meta(v)
    meta.update(changes)
    marker_path(v).write_text(json.dumps(meta), encoding="utf-8")
    marker._cache.clear()   # bỏ bộ đệm kết quả kiểm, giữ nguyên khoá


class TestForgery:
    def test_signed_marker_accepted(self, tmp_path):
        v = _video(tmp_path)
        write_marker(v, PrivacyConfig(enabled=True))
        meta = _meta(v)
        assert meta["kind"] == "anonymized" and meta["sig"] and meta["key_id"]
        assert is_servable(v) and is_anonymized(v)

    def test_handwritten_marker_refused(self, tmp_path):
        # Kiểu giả mạo v2.2: tự viết JSON "anonymized": true cạnh video gốc.
        v = _video(tmp_path, data=b"raw-video")
        marker_path(v).write_text(json.dumps({
            "anonymized": True, "synthetic": False,
            "sha256": marker.sha256_file(v)}), encoding="utf-8")
        st = marker.marker_status(v)
        assert not st.ok and "chưa ký" in st.reason
        assert not is_servable(v)

    def test_flipping_kind_breaks_signature(self, tmp_path):
        v = _video(tmp_path)
        write_marker(v, PrivacyConfig(enabled=True))
        _rewrite(v, kind="synthetic", synthetic=True, anonymized=False, source="simulator")
        st = marker.marker_status(v)
        assert not st.ok and st.reason == "chữ ký sai"

    def test_marker_copied_to_other_video_refused(self, tmp_path):
        good = _video(tmp_path, "good.mp4")
        write_marker(good, PrivacyConfig(enabled=True))
        raw = _video(tmp_path, "raw.mp4", b"raw-video")
        marker_path(raw).write_text(marker_path(good).read_text(encoding="utf-8"),
                                    encoding="utf-8")
        assert not is_servable(raw)
        assert "SHA-256" in marker.marker_status(raw).reason

    def test_unknown_key_refused(self, tmp_path):
        v = _video(tmp_path)
        write_marker(v, PrivacyConfig(enabled=True))
        marker.reset()                       # quên khoá tạm: chữ ký của khoá lạ
        st = marker.marker_status(v)
        assert not st.ok and "không nằm trong" in st.reason

    def test_revoked_key_refused(self, tmp_path, monkeypatch):
        kid = marker.init_key("thử", path=tmp_path / "k.key", trust=tmp_path / "t.yaml")
        monkeypatch.setenv("SAFEROAD_MARKER_KEY_FILE", str(tmp_path / "k.key"))
        monkeypatch.setenv("SAFEROAD_MARKER_TRUST", str(tmp_path / "t.yaml"))
        marker.reset()
        v = _video(tmp_path)
        write_marker(v, PrivacyConfig(enabled=True))
        assert _meta(v)["key_id"] == kid and is_servable(v)
        # Thu hồi: bỏ khoá ký khỏi máy + đánh dấu revoked trong file tin cậy.
        (tmp_path / "k.key").unlink()
        text = (tmp_path / "t.yaml").read_text(encoding="utf-8")
        (tmp_path / "t.yaml").write_text(text.replace(f"id: {kid}", f"id: {kid}\n  revoked: true"),
                                         encoding="utf-8")
        marker.reset()
        assert not is_servable(v)

    def test_unsigned_when_no_key(self, tmp_path):
        marker.reset()                       # không khoá file, không khoá tạm
        v = _video(tmp_path)
        write_marker(v, PrivacyConfig(enabled=True))
        assert _meta(v)["sig"] is None
        assert not is_servable(v)


class TestSyntheticProvenance:
    def test_synthetic_needs_simulator_source(self, tmp_path):
        v = _video(tmp_path)
        write_marker(v, PrivacyConfig(), synthetic=True, source="anonymizer")
        st = marker.marker_status(v)
        assert not st.ok and "nguồn" in st.reason
        assert not is_synthetic(v)

    def test_simulator_marker_accepted(self, tmp_path):
        v = _video(tmp_path)
        write_marker(v, PrivacyConfig(), synthetic=True)
        assert is_synthetic(v) and not is_anonymized(v)

    def test_resign_cannot_upgrade_to_synthetic(self, tmp_path, monkeypatch):
        v = _video(tmp_path)
        write_marker(v, PrivacyConfig(enabled=True))
        with pytest.raises(ValueError, match="mô phỏng"):
            marker.resign(v, "Người A", kind="synthetic")


class TestResignAndCli:
    def _with_key(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SAFEROAD_MARKER_KEY_FILE", str(tmp_path / "k.key"))
        monkeypatch.setenv("SAFEROAD_MARKER_TRUST", str(tmp_path / "t.yaml"))
        marker.reset()
        assert cli_main(["marker", "init", "--owner", "nhóm thử"]) == 0

    def test_init_refuses_overwrite(self, tmp_path, monkeypatch, capsys):
        self._with_key(tmp_path, monkeypatch)
        assert cli_main(["marker", "init"]) == 2
        assert "đã có" in capsys.readouterr().err

    def test_rebind_after_storage_rewrote_bytes(self, tmp_path, monkeypatch):
        # Kho file chèn siêu dữ liệu vào mp4 => SHA đổi => phải xem lại và ký lại.
        self._with_key(tmp_path, monkeypatch)
        v = _video(tmp_path)
        write_marker(v, PrivacyConfig(enabled=True), stats={"frames": 3})
        old_sha = _meta(v)["sha256"]
        v.write_bytes(b"masked-bytes+metadata-box")
        marker.reset()
        assert cli_main(["marker", "verify", str(v)]) == 1
        assert cli_main(["marker", "sign", str(v)]) == 1          # thiếu --reviewed-by
        assert cli_main(["marker", "sign", str(v), "--reviewed-by", "Người A"]) == 0
        meta = _meta(v)
        assert meta["resigned"]["previous_sha256"] == old_sha
        assert meta["resigned"]["by"] == "Người A" and meta["stats"] == {"frames": 3}
        assert meta["source"] == "anonymizer"
        assert cli_main(["marker", "verify", str(v)]) == 0

    def test_legacy_unsigned_marker_can_be_signed_after_review(self, tmp_path, monkeypatch):
        self._with_key(tmp_path, monkeypatch)
        v = _video(tmp_path)
        marker_path(v).write_text(json.dumps({"anonymized": True, "synthetic": False,
                                              "sha256": marker.sha256_file(v)}),
                                  encoding="utf-8")
        assert not is_servable(v)
        marker.resign(v, "Người B", note="đã xem hết 600 khung")
        marker.reset()
        assert is_servable(v) and _meta(v)["source"] == "manual"

    def test_key_file_never_in_trust_file(self, tmp_path, monkeypatch):
        self._with_key(tmp_path, monkeypatch)
        seed = (tmp_path / "k.key").read_text(encoding="utf-8").strip().splitlines()[-1]
        assert seed not in (tmp_path / "t.yaml").read_text(encoding="utf-8")


def test_payload_is_plain_text_for_static_site():
    # build_static_site.mjs ký/kiểm lại đúng chuỗi này bằng Node - giữ định dạng ổn định.
    p = marker.payload({"sha256": "ab", "kind": "synthetic", "source": "simulator",
                        "created": "2026-11-28T00:00:00", "key_id": "k"}).decode()
    assert p == ("saferoad-privacy-marker/v1\nsha256=ab\nkind=synthetic\nsource=simulator\n"
                 "created=2026-11-28T00:00:00\nkey=k")


def test_status_cache_follows_file_changes(tmp_path):
    v = _video(tmp_path)
    write_marker(v, PrivacyConfig(enabled=True))
    assert is_servable(v)
    import os
    import time
    v.write_bytes(b"swapped-raw-video!!")      # đổi cỡ => khoá bộ đệm đổi
    os.utime(v, (time.time() + 5, time.time() + 5))
    assert not is_servable(v)
