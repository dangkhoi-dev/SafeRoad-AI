"""Chính sách lưu trữ tối thiểu: mỗi loại dữ liệu có thời hạn, hết hạn là xoá.

Nguyên tắc (xem ``docs/privacy/CHINH_SACH_LUU_XOA.md``):

* Video gốc chưa che là dữ liệu nguy hiểm nhất => giữ ngắn nhất (video tải lên
  bản demo bị xoá ngay khi xử lý xong; lệnh ``purge`` dọn phần sót lại sau 1 giờ).
* Video đã che chỉ để minh hoạ/rà soát => 30 ngày.
* Sự kiện (TTC/PET, toạ độ mặt đất, không có ảnh) => 365 ngày, đủ cho thống kê
  điểm đen theo mùa. Sau đó chỉ còn số liệu tổng hợp.
* Mỗi lần xoá đều ghi nhật ký (đường dẫn, quy tắc, tuổi file) - không ghi nội dung.

An toàn khi xoá: chỉ xoá trong ``root``; đường dẫn đi qua symlink trỏ ra ngoài
``root`` bị bỏ qua; ``dry_run=True`` chỉ liệt kê.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RetentionRule:
    name: str
    patterns: list[str]
    max_age_hours: float
    description: str = ""


@dataclass
class RetentionPolicy:
    root: str = "."
    rules: list[RetentionRule] = field(default_factory=list)
    exempt: list[str] = field(default_factory=list)
    #: Phiên trong SQLite cũ hơn ngần này ngày bị xoá (0 = không xoá).
    db_max_age_days: float = 365.0
    db_paths: list[str] = field(default_factory=lambda: ["data/outputs/saferoad.db"])
    audit_log: str = "data/outputs/privacy_audit.jsonl"

    @classmethod
    def load(cls, path: str | Path) -> "RetentionPolicy":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        rules = [RetentionRule(**r) for r in raw.pop("rules", [])]
        return cls(rules=rules, **raw)

    @classmethod
    def default(cls, root: str | Path = ".") -> "RetentionPolicy":
        return cls(root=str(root), rules=[
            RetentionRule("raw_upload", ["data/jobs/incoming/*", "data/jobs/*/upload.*",
                                         "data/jobs/*/overlay_raw.mp4"],
                          1, "Video gốc tải lên + overlay trung gian"),
            RetentionRule("job_outputs", ["data/jobs/*"], 24,
                          "Kết quả chạy thử trên bản demo"),
            RetentionRule("anonymized_video",
                          ["data/outputs/**/overlay*.mp4", "data/outputs/**/*_anon*.mp4"],
                          30 * 24, "Video đã che để minh hoạ/rà soát"),
            RetentionRule("raw_capture", ["data/raw/capture/**/*"], 7 * 24,
                          "Video tự quay chưa che (chỉ trên máy nghiên cứu)"),
        ], exempt=["data/raw/README.md"])


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _log(policy: RetentionPolicy, root: Path, entry: dict[str, Any]) -> None:
    p = root / policy.audit_log
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def purge(policy: RetentionPolicy, now: float | None = None,
          dry_run: bool = False) -> dict[str, Any]:
    """Xoá dữ liệu quá hạn theo ``policy``. Trả về báo cáo (đã/ sẽ xoá gì)."""
    now = time.time() if now is None else now
    root = Path(policy.root)
    exempt = {(root / e).resolve() for e in policy.exempt}
    report: dict[str, Any] = {"dry_run": dry_run, "deleted": [], "skipped_unsafe": [],
                              "db_sessions_deleted": 0}
    seen: set[Path] = set()
    for rule in policy.rules:
        for pat in rule.patterns:
            for p in sorted(root.glob(pat)):
                rp = p.resolve() if p.exists() else p
                if rp in seen or rp in exempt:
                    continue
                if p.is_symlink() or not _inside(p, root):
                    report["skipped_unsafe"].append(str(p))
                    continue
                try:
                    age_h = (now - p.stat().st_mtime) / 3600.0
                except FileNotFoundError:
                    continue
                if age_h < rule.max_age_hours:
                    continue
                seen.add(rp)
                entry = {"time": datetime.fromtimestamp(now).isoformat(timespec="seconds"),
                         "action": "would_delete" if dry_run else "delete",
                         "rule": rule.name, "path": str(p.relative_to(root)),
                         "age_hours": round(age_h, 1)}
                report["deleted"].append(entry)
                if dry_run:
                    continue
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
                _log(policy, root, entry)

    if policy.db_max_age_days > 0:
        from .db import EventStore

        cutoff = (datetime.fromtimestamp(now) - timedelta(days=policy.db_max_age_days))
        for db in policy.db_paths:
            dbp = root / db
            if not dbp.exists() or dry_run:
                continue
            n = EventStore(dbp).purge_sessions_before(cutoff.isoformat(timespec="seconds"))
            report["db_sessions_deleted"] += n
            if n:
                _log(policy, root, {"time": datetime.fromtimestamp(now).isoformat(
                    timespec="seconds"), "action": "delete", "rule": "event_db",
                    "path": db, "sessions": n})
    return report


def delete_now(path: str | Path, reason: str, policy: RetentionPolicy | None = None) -> bool:
    """Xoá ngay một file (vd. video tải lên sau khi xử lý) và ghi nhật ký."""
    p = Path(path)
    if not p.exists():
        return False
    p.unlink(missing_ok=True)
    if policy is not None:
        _log(policy, Path(policy.root), {
            "time": datetime.now().isoformat(timespec="seconds"), "action": "delete",
            "rule": reason, "path": p.name})
    return True
