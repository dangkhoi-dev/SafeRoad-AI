"""Phân quyền truy cập dashboard theo vai trò + nhật ký truy cập.

Thiết kế (chi tiết: ``docs/privacy/KIEM_SOAT_TRUY_CAP.md``)
-----------------------------------------------------------
* **Không có quyền nào xem video gốc chưa che qua dashboard** - kể cả admin.
  Video gốc chỉ nằm trên máy nghiên cứu; dashboard chỉ phát file có dấu
  "đã ẩn danh" (``*.privacy.json`` cạnh video) do bước ẩn danh ghi ra.
* Vai trò lồng nhau, quyền tối thiểu:

  ========  ==========================================================
  public    chỉ số liệu GỘP: ô lưới 10 m × khung 15 phút, ô < 5 sự kiện bị bỏ;
            không mã sự kiện/frame/toạ độ ảnh/mã track, không bảng hành vi theo xe
  viewer    + danh sách từng sự kiện, bảng hành vi, xem video ĐÃ che (overlay)
  reviewer  + màn hình rà soát nhãn, ghi nhãn
  admin     + đọc nhật ký truy cập/xoá, chạy dọn dữ liệu quá hạn
  ========  ==========================================================

* Token ngẫu nhiên 32 byte, chỉ lưu **SHA-256** trong file người dùng; mất file
  cũng không lộ token. Gửi qua header ``Authorization: Bearer`` hoặc cookie
  HttpOnly (thẻ ``<video>`` không gửi được header).
* Mọi lần xem video, ghi nhãn, đăng nhập, bị từ chối => một dòng JSONL
  (thời điểm, người, vai trò, hành động, tài nguyên, IP, kết quả).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROLES = ("public", "viewer", "reviewer", "admin")

PERMISSIONS: dict[str, set[str]] = {
    "public": {"aggregate"},
    "viewer": {"aggregate", "events", "video_anonymized"},
    "reviewer": {"aggregate", "events", "video_anonymized", "review"},
    "admin": {"aggregate", "events", "video_anonymized", "review", "audit", "purge"},
}
#: Quyền KHÔNG cấp cho bất kỳ vai trò nào - ghi ra đây để kiểm thử khẳng định.
FORBIDDEN_FOR_ALL = {"video_raw", "identify_person", "plate_lookup", "export_identity"}

COOKIE = "saferoad_token"


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass
class Principal:
    user: str
    role: str

    def can(self, perm: str) -> bool:
        return perm in PERMISSIONS.get(self.role, set())


ANONYMOUS = Principal("anonymous", "public")


class AccessControl:
    """Nạp danh sách người dùng (token đã băm) và ghi nhật ký truy cập."""

    def __init__(self, users_file: str | Path | None = None,
                 audit_log: str | Path = "data/outputs/access_audit.jsonl",
                 anonymous_role: str = "public", users_json: str | None = None):
        self.users_file = Path(users_file) if users_file else None
        # Bản deploy: nội dung access_users.json (chỉ mã băm) nằm trong secret
        # SAFEROAD_ACCESS_JSON, không nằm trong image/kho git công khai (F9).
        self.users_json = users_json
        self.audit_log = Path(audit_log)
        if anonymous_role not in ROLES or anonymous_role == "admin":
            raise ValueError("Vai trò mặc định cho khách không hợp lệ (không được là admin)")
        self.anonymous = Principal("anonymous", anonymous_role)
        self._lock = threading.Lock()
        self._users: dict[str, Principal] = {}
        self.reload()

    @classmethod
    def from_env(cls) -> "AccessControl":
        return cls(os.environ.get("SAFEROAD_ACCESS_FILE", "configs/access_users.json"),
                   os.environ.get("SAFEROAD_ACCESS_LOG", "data/outputs/access_audit.jsonl"),
                   os.environ.get("SAFEROAD_ANON_ROLE", "public"),
                   users_json=os.environ.get("SAFEROAD_ACCESS_JSON") or None)

    def reload(self) -> None:
        users: dict[str, Principal] = {}
        self._mtime = self.users_file.stat().st_mtime if (
            self.users_file and self.users_file.exists()) else 0.0
        raw: dict = {}
        if self.users_json:
            raw = json.loads(self.users_json)
        elif self.users_file and self.users_file.exists():
            raw = json.loads(self.users_file.read_text(encoding="utf-8"))
        if raw:
            for u in raw.get("users", []):
                if u.get("role") not in ROLES or u.get("disabled"):
                    continue
                users[u["token_sha256"]] = Principal(u["user"], u["role"])
        self._users = users

    def authenticate(self, token: str | None) -> Principal | None:
        """Trả về người dùng; ``None`` nếu token sai (khác với không gửi token)."""
        if not token:
            return self.anonymous
        # Nạp lại khi file người dùng đổi: thu hồi có hiệu lực ngay, không cần khởi động lại.
        mtime = self.users_file.stat().st_mtime if (
            self.users_file and self.users_file.exists()) else 0.0
        if mtime != self._mtime:
            self.reload()
        h = hash_token(token)
        for known, p in self._users.items():
            if hmac.compare_digest(known, h):
                return p
        return None

    def log(self, who: Principal, action: str, resource: str, ok: bool,
            ip: str = "", detail: str = "") -> None:
        entry = {"time": datetime.now().isoformat(timespec="seconds"), "user": who.user,
                 "role": who.role, "action": action, "resource": resource,
                 "result": "allow" if ok else "deny", "ip": ip}
        if detail:
            entry["detail"] = detail
        with self._lock:
            self.audit_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.audit_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def add_user(users_file: str | Path, user: str, role: str) -> str:
    """Thêm/ghi đè người dùng, trả về token (chỉ hiện MỘT lần, không lưu bản rõ)."""
    if role not in ROLES or role == "public":
        raise ValueError(f"Vai trò phải là một trong {ROLES[1:]}")
    path = Path(users_file)
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"users": []}
    token = secrets.token_urlsafe(32)
    raw["users"] = [u for u in raw.get("users", []) if u.get("user") != user]
    raw["users"].append({"user": user, "role": role, "token_sha256": hash_token(token),
                         "created": datetime.now().isoformat(timespec="seconds")})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:  # pragma: no cover - Windows
        pass
    return token


def revoke_user(users_file: str | Path, user: str) -> bool:
    path = Path(users_file)
    if not path.exists():
        return False
    raw = json.loads(path.read_text(encoding="utf-8"))
    before = len(raw.get("users", []))
    raw["users"] = [u for u in raw.get("users", []) if u.get("user") != user]
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(raw["users"]) < before
