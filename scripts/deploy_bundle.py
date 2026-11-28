"""Gói deploy của bản demo: chỉ chép đúng những file máy chủ cần (F9).

Trước v2.3, script deploy chép cả thư mục ``configs/`` (có thể có
``access_users.json``), mọi ``data/outputs/*.json`` và CSV rà soát, cả
``docs/assets`` (ảnh đường phố thật chưa che) và ``data/samples/demo_sample.mp4``
dù video đó chưa che - rồi đẩy lên một Space **công khai**. Từ v2.3:

* danh sách file là **danh sách cho phép** (``ALLOW``), không phải danh sách cấm;
* video chỉ vào gói khi có dấu ``.privacy.json`` hợp lệ (có chữ ký, SHA khớp);
  gói công khai chỉ nhận video **mô phỏng**;
* ``scan_bundle`` quét lại gói đã dựng; còn vấn đề nào là dừng, không đẩy.

    python scripts/deploy_bundle.py build/bundle_check      # dựng thử + quét
"""

from __future__ import annotations

import fnmatch
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: File/thư mục mã nguồn (thư mục chép đệ quy, bỏ cache).
CODE = ["Dockerfile", ".dockerignore", "pyproject.toml", "README.md", "src",
        "scripts/download_assets.py"]
#: Cấu hình: chỉ YAML. access_users.json, khoá ký... không bao giờ là YAML.
CONFIG_GLOB = "configs/*.yaml"
MODELS = ["models/behavior_clf.joblib", "models/saferoad_street_yolo11n.pt", "models/.gitkeep"]
#: Kết quả máy chủ đọc (server.py: results + /api/evaluation). Test giữ hai nơi khớp nhau.
SERVER_OUTPUTS = [
    "results.json", "evaluation.json", "evaluation_grid.json",
    "evaluation_street.json", "evaluation_street_pretrained_test.json",
    "evaluation_street_finetuned_test.json", "evaluation_real.json",
    "evaluation_mvti_pretrained_test.json", "evaluation_mvti_finetuned_test.json",
    "calibration_street.json",
]
#: Video có thể vào gói (khi dấu hợp lệ): video overlay minh hoạ và video mẫu.
VIDEOS = ["docs/assets/demo_overlay.mp4", "docs/assets/dense_traffic_masked_40s.mp4",
          "data/samples/demo_sample.mp4"]

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
#: Không bao giờ được có trong gói, dù ai thêm vào danh sách cho phép.
FORBIDDEN = [
    "configs/access_users*.json", "*.key", "*.pem", ".env", "*.env",
    "*.jsonl", "*.jsonl.*", "*.db", "*.db-wal", "*.db-shm",
    "data/raw/*", "data/processed/*", "data/jobs/*", "data/yolo_*",
    "data/outputs/labels_*", "data/outputs/review_candidates_*", "data/outputs/archive*",
    "data/samples/*.pkl",
]


@dataclass
class BundleReport:
    included: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)


def _status(path: Path):
    sys.path.insert(0, str(ROOT / "src"))
    from saferoad.privacy.marker import marker_status

    return marker_status(path)


def video_allowed(path: Path, public: bool) -> tuple[bool, str]:
    st = _status(path)
    if not st.ok:
        return False, f"dấu không hợp lệ: {st.reason}"
    if public and st.kind != "synthetic":
        return False, "gói công khai chỉ nhận video mô phỏng (video này là video thật đã che)"
    return True, st.kind or ""


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "*.egg-info", "*.jsonl", "*.key"))
    else:
        shutil.copy2(src, dst)


def build_bundle(root: Path, work: Path, public: bool) -> BundleReport:
    """Chép các file được phép từ ``root`` sang ``work`` (xoá nội dung cũ trừ .git)."""
    root, work = Path(root), Path(work)
    rep = BundleReport()
    work.mkdir(parents=True, exist_ok=True)
    for p in work.iterdir():
        if p.name == ".git":
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()

    rels = list(CODE) + list(MODELS)
    rels += [str(p.relative_to(root)).replace("\\", "/") for p in sorted(root.glob(CONFIG_GLOB))]
    rels += [f"data/outputs/{n}" for n in SERVER_OUTPUTS]
    for rel in rels:
        src = root / rel
        if src.exists():
            _copy(src, work / rel)
            rep.included.append(rel)
    for rel in VIDEOS:
        src = root / rel
        if not src.exists():
            continue
        ok, why = video_allowed(src, public)
        if ok:
            _copy(src, work / rel)
            _copy(src.with_name(src.name + ".privacy.json"), work / (rel + ".privacy.json"))
            rep.included.append(f"{rel} ({why})")
        else:
            rep.skipped.append((rel, why))
    keep = work / "data" / "samples" / ".gitkeep"
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_text("", encoding="utf-8")
    return rep


def _match(rel: str, pattern: str) -> bool:
    return fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel.rsplit("/", 1)[-1], pattern)


def scan_bundle(work: Path, public: bool) -> list[str]:
    """Các vấn đề còn trong gói đã dựng; rỗng = an toàn để đẩy."""
    work = Path(work)
    problems: list[str] = []
    for p in sorted(work.rglob("*")):
        if not p.is_file() or ".git" in p.relative_to(work).parts:
            continue
        rel = str(p.relative_to(work)).replace("\\", "/")
        for pat in FORBIDDEN:
            if _match(rel, pat):
                problems.append(f"{rel}: file cấm ({pat})")
                break
        ext = p.suffix.lower()
        if ext in VIDEO_EXT:
            ok, why = video_allowed(p, public)
            if not ok:
                problems.append(f"{rel}: {why}")
        elif ext in IMAGE_EXT and not rel.startswith("src/"):
            # Ảnh ngoài giao diện thường là khung hình camera thật (docs/assets).
            problems.append(f"{rel}: ảnh ngoài mã nguồn - có thể là khung hình thật chưa che")
    return problems


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default=str(ROOT / "build" / "bundle_check"))
    ap.add_argument("--public", action="store_true")
    args = ap.parse_args()
    rep = build_bundle(ROOT, Path(args.out), args.public)
    for rel in rep.included:
        print(f"  + {rel}")
    for rel, why in rep.skipped:
        print(f"  - {rel}: {why}")
    problems = scan_bundle(Path(args.out), args.public)
    for msg in problems:
        print(f"  ✗ {msg}")
    print("✓ Gói sạch" if not problems else f"✗ {len(problems)} vấn đề - không được đẩy")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
