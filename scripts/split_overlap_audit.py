"""Bảng giao nhau train / val / test theo video, thời gian và ID xe (góp ý mục 5).

    python scripts/split_overlap_audit.py --out data/outputs/split_overlap_audit.json

Với mỗi bộ dữ liệu (đại lộ, MVTI), dựng lại đúng cách chia mà
scripts/export_street_yolo.py dùng (theo khung hình, có khoảng trống), rồi:

* số khung / ảnh mỗi phần, khoảng trống thời gian giữa train và test;
* khoảng cách giữa hai ảnh train liền nhau (ảnh liền kề cùng một chuỗi gần như
  trùng nhau - cỡ mẫu hiệu dụng nhỏ hơn số ảnh);
* nếu có bundle nhãn (.pkl): số ID xe mỗi phần, số ID xuất hiện ở CẢ train và test,
  số hộp test thuộc các ID đó, và các ID "chưa thấy" dùng cho phép đo tổng quát.

Không có bundle nhãn thì chỉ in phần tham số chia và ghi rõ trường còn thiếu - KHÔNG
suy đoán số ID.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

#: Tham số chia đúng như lệnh trong HUONG_DAN_TRIEN_KHAI.md.
DATASETS = {
    "street": {"video": "data/processed/street/street_labeled_0_300s.mp4",
               "bundle": "data/processed/street/street_groundtruth.pkl",
               "fps": 30.0, "n_frames": 9000, "train_end": 6300, "test_start": 6600,
               "train_step": 10, "val_step": 30, "camera": "Đại lộ Kaggle (1 camera mái nhà)"},
    "mvti": {"video": "data/processed/mvti/infrastructure.mp4",
             "bundle": "data/processed/mvti/infrastructure_groundtruth.pkl",
             "fps": 30.0, "n_frames": 2441, "train_end": 1500, "test_start": 1700,
             "train_step": 5, "val_step": 15, "camera": "MVTI Infrastructure (1 camera hạ tầng)"},
}


def audit(name: str, d: dict, root: Path) -> dict:
    fps = d["fps"]
    train = list(range(0, d["train_end"], d["train_step"]))
    val = list(range(d["test_start"], d["n_frames"], d["val_step"]))
    test = list(range(d["test_start"], d["n_frames"]))
    row = {
        "dataset": name, "camera": d["camera"], "video_split": "cùng một video, chia theo thời gian",
        "train_frames": f"{train[0]}-{d['train_end'] - 1} (mỗi {d['train_step']} khung lấy 1 ảnh)",
        "n_train_images": len(train),
        "gap_s": round((d["test_start"] - d["train_end"]) / fps, 2),
        "test_frames": f"{d['test_start']}-{d['n_frames'] - 1}",
        "val_frames": f"lấy từ đoạn test, mỗi {d['val_step']} khung ({len(val)} ảnh) - "
                      "chỉ theo dõi, trọng số dùng là last.pt (train_street_yolo.py)",
        "val_inside_test": True,
        "adjacent_train_image_spacing_s": round(d["train_step"] / fps, 3),
        "frame_overlap_train_test": len(set(train) & set(test)),
    }
    bpath = root / d["bundle"]
    if not bpath.exists():
        row["ids"] = None
        row["missing"] = (f"thiếu {d['bundle']} - không tính được số ID xe chung giữa train và test; "
                          "chạy lại sau khi dựng bundle (saferoad prepare-street / prepare-real)")
        return row
    from saferoad.utils.bundle import load_bundle

    seq = load_bundle(bpath)["sequence"]
    tr_set, te_set = set(train), set(test)
    ids_train, ids_test, boxes_test_seen, boxes_test = set(), set(), 0, 0
    for f, idmap in seq.id_map.items():
        for _i, oid in idmap.items():
            if f in tr_set:
                ids_train.add(oid)
    for f, idmap in seq.id_map.items():
        if f in te_set:
            for _i, oid in idmap.items():
                ids_test.add(oid)
                boxes_test += 1
                boxes_test_seen += oid in ids_train
    shared = ids_train & ids_test
    row["ids"] = {"n_ids_train_images": len(ids_train), "n_ids_test": len(ids_test),
                  "n_ids_in_both": len(shared), "n_ids_test_unseen": len(ids_test - ids_train),
                  "boxes_test": boxes_test, "boxes_test_of_seen_ids": boxes_test_seen,
                  "share_test_boxes_seen": round(boxes_test_seen / boxes_test, 4) if boxes_test else None}
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=str(ROOT / "data" / "outputs" / "split_overlap_audit.json"))
    args = ap.parse_args()
    rows = [audit(k, v, Path(args.root)) for k, v in DATASETS.items()]
    # Số đã lưu từ lần chạy của đội (evaluate-real --seen-before) để đối chiếu.
    stored = {}
    for k in ("mvti_finetuned_test", "mvti_pretrained_test"):
        p = Path(args.root) / "data" / "outputs" / f"evaluation_{k}.json"
        if p.exists():
            u = json.loads(p.read_text(encoding="utf-8")).get("detection_unseen_objects") or {}
            stored[k] = {x: u.get(x) for x in ("mAP50", "n_gt", "n_unseen_tracks", "n_test_tracks",
                                               "seen_before_frame")}
    out = {"datasets": rows, "stored_unseen_results": stored,
           "note": "Đại lộ chưa có phép đo trên xe chưa thấy (evaluate-real chưa chạy --seen-before cho "
                   "street); MVTI: 'đã thấy' = xuất hiện trước khung 1500, không phải 'có trong ảnh train'."}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
