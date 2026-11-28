"""Cấu hình chung cho bộ kiểm thử."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_marker_keys(tmp_path_factory, monkeypatch):
    """Mỗi ca kiểm thử dùng khoá ký tạm riêng, không đụng khoá thật của nhóm.

    Dấu .privacy.json phải có chữ ký (F8). Ca nào cần kiểm "không có khoá" hay
    "khoá lạ" thì tự gọi ``marker.reset()`` sau khi đổi biến môi trường.
    """
    from saferoad.privacy import marker

    d = tmp_path_factory.mktemp("marker_keys")
    monkeypatch.setenv("SAFEROAD_MARKER_KEY_FILE", str(d / "none.key"))
    monkeypatch.setenv("SAFEROAD_MARKER_TRUST", str(d / "trust.yaml"))
    marker.reset()
    marker.use_ephemeral_signer()
    yield
    marker.reset()
