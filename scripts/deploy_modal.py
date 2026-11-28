"""Bản demo chạy thật trên Modal (https://modal.com) - thay cho Hugging Face Spaces.

Từ tháng 7/2026, Hugging Face chỉ cho chạy Space Docker/Gradio với tài khoản PRO.
Modal có 30 USD credit mỗi tháng và chỉ tính tiền lúc có người dùng (tự tắt khi
không ai truy cập), nên một bản demo cho hội đồng chấm gần như không tốn gì.

    pip install modal
    modal setup                              # đăng nhập một lần (mở trình duyệt)
    modal deploy scripts/deploy_modal.py     # in ra link https://...modal.run

Máy chủ trên Modal giống hệt bản Docker: FastAPI + dashboard, tab "Chạy thử video"
chạy YOLO11n → ByteTrack → quỹ đạo mặt đất → TTC/PET ngay khi người xem bấm.
Link *.modal.run ai có cũng mở được, nên gói được coi là CÔNG KHAI (F9, v2.3):
chỉ chép danh sách cho phép trong scripts/deploy_bundle.py (cấu hình YAML, hai
model, kết quả JSON máy chủ đọc), và chỉ video MÔ PHỎNG có dấu hợp lệ. Gói được
dựng vào build/modal_bundle và quét lại; còn vấn đề nào là dừng, không deploy.
Người dùng dashboard: modal secret create saferoad-access SAFEROAD_ACCESS_JSON="$(cat configs/access_users.json)"
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = "/root/app"
BUNDLE = ROOT / "build" / "modal_bundle"

if modal.is_local():
    # Chỉ chạy trên máy deploy (trong container Modal không có thư mục scripts/).
    sys.path.insert(0, str(ROOT / "scripts"))
    from deploy_bundle import build_bundle, scan_bundle

    _rep = build_bundle(ROOT, BUNDLE, public=True)
    for _rel, _why in _rep.skipped:
        print(f"  - bỏ {_rel}: {_why}")
    _problems = scan_bundle(BUNDLE, public=True)
    if _problems:
        raise SystemExit("Gói deploy còn vấn đề, không deploy:\n  " + "\n  ".join(_problems))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    # PyTorch bản CPU trước, để pip không kéo bản CUDA vài GB.
    .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_file(BUNDLE / "pyproject.toml", f"{APP_DIR}/pyproject.toml", copy=True)
    .add_local_file(BUNDLE / "README.md", f"{APP_DIR}/README.md", copy=True)
    .add_local_dir(BUNDLE / "src", f"{APP_DIR}/src", copy=True)
    .run_commands(f"pip install -e {APP_DIR}")
    .add_local_file(BUNDLE / "scripts" / "download_assets.py",
                    f"{APP_DIR}/scripts/download_assets.py", copy=True)
    .run_commands(f"cd {APP_DIR} && mkdir -p models && python scripts/download_assets.py")
    .env({
        "OMP_NUM_THREADS": "4",
        "SAFEROAD_MAX_SECONDS": "30",
        "SAFEROAD_SAMPLE_PRESET": "street",
        "SAFEROAD_JOBS_DIR": "/tmp/saferoad_jobs",
    })
    # Các bước dưới gắn file lúc container khởi động - sửa cấu hình/kết quả rồi
    # deploy lại không phải dựng lại image. Mọi file lấy từ gói đã quét.
    .add_local_dir(BUNDLE / "configs", f"{APP_DIR}/configs")
    .add_local_file(BUNDLE / "models" / "behavior_clf.joblib",
                    f"{APP_DIR}/models/behavior_clf.joblib")
    .add_local_file(BUNDLE / "models" / "saferoad_street_yolo11n.pt",
                    f"{APP_DIR}/models/saferoad_street_yolo11n.pt")
    .add_local_dir(BUNDLE / "data", f"{APP_DIR}/data")
    .add_local_dir(BUNDLE / "docs", f"{APP_DIR}/docs")
)

app = modal.App("saferoad-ai", image=image)


@app.function(
    # Cần đăng nhập vai trò viewer trở lên: tạo secret bằng lệnh ở đầu file rồi thêm
    # secrets=[modal.Secret.from_name("saferoad-access")]. Không bao giờ mount file.
    cpu=2.0,                 # 2 lõi vật lý
    memory=4096,
    max_containers=1,        # trạng thái các lượt chạy nằm trong bộ nhớ một container
    scaledown_window=900,    # giữ ấm 15 phút sau lượt truy cập cuối
    timeout=600,
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="saferoad-ai")
def web():
    import os

    os.chdir(APP_DIR)
    from saferoad.config import Config
    from saferoad.dashboard.server import create_app

    cfg = Config()
    cfg.output_dir = "data/outputs"
    sample = "data/samples/demo_sample.mp4"
    return create_app(
        cfg,
        results_path="data/outputs/results.json",
        video_path="docs/assets/dense_traffic_masked_40s.mp4",
        demo=True,
        sample_video=sample if os.path.exists(sample) else None,
    )
