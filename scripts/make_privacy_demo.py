"""Dựng video minh hoạ ẩn danh: v2.0 vs v2.1 vs v2.2, đo cả rò rỉ lẫn che quá tay.

Dùng cảnh MÔ PHỎNG (không có người thật) nhưng vẽ thêm biển số giả ("SIM-xxx")
và khuôn mặt giả lên từng đối tượng, nên biết chính xác vùng nhạy cảm ở đâu
(nhãn chuẩn) => đo được tỉ lệ rò rỉ thật sự thay vì chỉ "nhìn thấy mờ".

Detector được mô phỏng hụt theo đúng những kiểu hay gặp ngoài thực tế:

* hụt ngắt quãng theo cụm (che khuất, rung camera) - mỗi đối tượng;
* luôn hụt vật nhỏ ở xa (bbox cao < ``--min-h`` px);
* bbox lệch ngẫu nhiên vài pixel;
* mất toàn bộ detection 0,5 s (detector treo/GPU quá tải);
* ném lỗi ở một frame;
* đoạn ánh sáng rất kém (tối 88%).

Ngoài rò rỉ còn đo **che quá tay** (người dùng phản ánh v2.1 che quá rộng, che
kín camera): diện tích khung bị che, số frame che toàn khung, phần thân đối tượng
còn nhìn thấy, điểm tiếp đất (dùng để vẽ quỹ đạo) còn nhìn thấy.

Kết quả:
  docs/assets/privacy_demo.mp4             - video ĐÃ CHE bằng v2.2, độ phân giải đầy đủ
  docs/assets/privacy_demo_compare.mp4     - so sánh ba cột v2.0 | v2.1 | v2.2
  data/outputs/privacy_demo_report.json    - số liệu cả ba bản
  data/outputs/privacy_demo_leaks.csv      - từng vùng bị phép đo đánh dấu (v2.1, v2.2)
  data/outputs/privacy_demo_leaks_v22.jpg  - ảnh cắt các vùng v2.2 bị đánh dấu, để người xem lại

  python scripts/make_privacy_demo.py --seed 23 --no-video   # chỉ số liệu, seed khác
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saferoad.config import PrivacyConfig  # noqa: E402
from saferoad.privacy.anonymize import Anonymizer, write_marker  # noqa: E402
import csv  # noqa: E402
from saferoad.privacy.verify import LEAK_CORR, detail_retention  # noqa: E402
from saferoad.simulation.render import SceneRenderer  # noqa: E402
from saferoad.simulation.scenario import build_and_simulate  # noqa: E402
from saferoad.types import Detection, VehicleClass  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from privacy_v21_reference import Anonymizer as AnonymizerV21  # noqa: E402
from privacy_v21_reference import v21_config  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# --------------------------------------------------------------------------- #
def paint_identities(img: np.ndarray, pairs, rng_seed: int = 0):
    """Vẽ biển số / khuôn mặt GIẢ lên đối tượng; trả về danh sách vùng nhạy cảm."""
    gt: list[tuple[str, tuple[int, int, int, int]]] = []
    for vid, det in pairs:
        x1, y1, x2, y2 = det.bbox
        w, h = x2 - x1, y2 - y1
        if w < 6 or h < 6:
            continue
        r = np.random.default_rng(vid * 7919 + rng_seed)
        if det.cls is VehicleClass.PEDESTRIAN:
            fw = max(5, int(w * 0.62))
            fh = max(6, int(h * 0.17))
            cx = int((x1 + x2) / 2)
            fx1, fy1 = cx - fw // 2, int(y1 + h * 0.02)
            if _face(img, fx1, fy1, fw, fh, r):
                gt.append(("face", (fx1, fy1, fx1 + fw, fy1 + fh)))
            continue
        # Biển số nằm trong thân xe (dải dưới), tỉ lệ ~3:1, lệch tâm ngẫu nhiên.
        ph = int(np.clip(min(w * 0.42 / 3.0, h * 0.16), 6, 40))
        pw = int(ph * 3)
        cx = int((x1 + x2) / 2 + r.uniform(-0.12, 0.12) * w)
        py = int(y1 + h * r.uniform(0.62, 0.92) - ph)
        px1 = cx - pw // 2
        if px1 < 0 or py < 0 or px1 + pw > img.shape[1] or py + ph > img.shape[0]:
            pass
        else:
            _plate(img, px1, py, pw, ph, f"SIM-{vid:03d}")
            gt.append(("plate", (px1, py, px1 + pw, py + ph)))
        if det.cls in (VehicleClass.MOTORCYCLE, VehicleClass.BICYCLE):
            fw = max(5, int(w * 0.30))
            fh = max(6, int(h * 0.22))
            fx1, fy1 = int((x1 + x2) / 2 - fw / 2), int(y1 + h * 0.02)
            if _face(img, fx1, fy1, fw, fh, r):
                gt.append(("face", (fx1, fy1, fx1 + fw, fy1 + fh)))
    return gt


def _plate(img, x, y, w, h, text):
    """Tấm biển trắng, chữ đen co vừa khít bên trong (vẽ trên ảnh con rồi dán)."""
    H, W = img.shape[:2]
    if x < 0 or y < 0 or x + w > W or y + h > H:
        return
    tile = np.full((h, w, 3), 245, np.uint8)
    scale = 1.0
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    scale = min((w - 2) / tw, (h - 2) / th)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.putText(tile, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (15, 15, 15), 1, cv2.LINE_AA)
    cv2.rectangle(tile, (0, 0), (w - 1, h - 1), (20, 20, 20), 1)
    img[y:y + h, x:x + w] = tile


def _face(img, x, y, w, h, rng):
    H, W = img.shape[:2]
    if x < 0 or y < 0 or x + w > W or y + h > H:
        return False
    skin = (int(rng.integers(120, 180)), int(rng.integers(150, 200)), int(rng.integers(190, 235)))
    roi = img[y:y + h, x:x + w]
    roi[:] = skin
    noise = rng.integers(-25, 25, roi.shape)
    roi[:] = np.clip(roi.astype(int) + noise, 0, 255).astype(np.uint8)
    ey = y + h // 3
    for ex in (x + w // 3, x + 2 * w // 3):
        cv2.circle(img, (ex, ey), max(1, w // 10), (30, 30, 30), -1)
    cv2.line(img, (x + w // 3, y + 3 * h // 4), (x + 2 * w // 3, y + 3 * h // 4), (40, 40, 120), 1)
    cv2.rectangle(img, (x, y), (x + w - 1, max(y, y + h // 6)), (30, 30, 50), -1)  # tóc
    return True


# --------------------------------------------------------------------------- #
class FlakyDetector:
    """Detector mô phỏng các kiểu hụt thực tế (xem docstring module).

    Hụt theo chuỗi Markov (đã hụt thì dễ hụt tiếp - đúng kiểu YOLO bỏ một vật nhiều
    frame liền), xác suất hụt dừng phụ thuộc cỡ vật, và trong cảnh tối detector hụt
    nhiều hơn hẳn. ``PROFILES`` cho các mức lỗi: ``v22`` là mô hình cũ (hụt ~25%,
    bản đánh giá chê là quá dễ); các hồ sơ còn lại khớp recall đo trên video thật ở
    ngưỡng vận hành (data/outputs/evaluation_*_test.json, recall50_op).
    """

    #: miss_large / miss_small: xác suất hụt DỪNG cho vật cao >= / < small_h px;
    #: stay: xác suất hụt tiếp khi frame trước đã hụt; dark_miss: hụt dừng trong tối.
    PROFILES = {
        # Mô hình của v2.2 (miss_start 0.08, stay 0.75 => hụt dừng ~24%, không theo cỡ).
        "v22": dict(miss_large=0.242, miss_small=0.242, stay=0.75, dark_miss=None),
        # YOLO11n tinh chỉnh trên đại lộ: recall50_op 0,37-0,45 => hụt ~55-63%.
        "street_ft": dict(miss_large=0.45, miss_small=0.70, stay=0.85, dark_miss=0.90),
        # YOLO11n gốc trên đại lộ: recall50_op 0,04-0,08 (min_area 0,05) => hụt ~90%+.
        "street_pre": dict(miss_large=0.85, miss_small=0.95, stay=0.92, dark_miss=0.97),
        # MVTI tinh chỉnh: recall50_op ~0,60 => hụt ~40%.
        "mvti_ft": dict(miss_large=0.30, miss_small=0.50, stay=0.80, dark_miss=0.85),
    }

    def __init__(self, fps: int, seed: int = 3, profile: str = "v22",
                 noise_px: float = 4.0, min_h: float = 34.0, small_h: float = 64.0,
                 outage=(9.0, 9.5), crash_t: float = 12.0):
        self.rng = np.random.default_rng(seed)
        self.missing: dict[int, bool] = {}
        self.profile = profile
        self.p = dict(self.PROFILES[profile])
        self.fps, self.noise_px, self.min_h, self.small_h = fps, noise_px, min_h, small_h
        self.outage = (int(outage[0] * fps), int(outage[1] * fps))
        self.crash = int(crash_t * fps)

    def _start(self, m: float) -> float:
        """Xác suất bắt đầu hụt để chuỗi Markov có tỉ lệ hụt dừng ``m``."""
        stay = self.p["stay"]
        return min(1.0, m * (1.0 - stay) / max(1e-6, 1.0 - m))

    def detect(self, pairs, idx, dark: bool = False):
        if idx == self.crash:
            raise RuntimeError("detector crash (mô phỏng)")
        if self.outage[0] <= idx < self.outage[1]:
            return [], "outage"
        out = []
        for vid, d in pairs:
            x1, y1, x2, y2 = d.bbox
            if y2 - y1 < self.min_h:
                continue
            m = self.p["miss_small"] if (y2 - y1) < self.small_h else self.p["miss_large"]
            if dark and self.p["dark_miss"] is not None:
                m = max(m, self.p["dark_miss"])
            was = self.missing.get(vid, False)
            p = self.p["stay"] if was else self._start(m)
            miss = self.rng.random() < p
            self.missing[vid] = miss
            if miss:
                continue
            j = self.rng.normal(0, self.noise_px, 4)
            out.append(Detection((x1 + j[0], y1 + j[1], x2 + j[2], y2 + j[3]), 0.8, d.cls))
        return out, "ok"


# --------------------------------------------------------------------------- #
def _txt(img, xy, text, size=18, color=(255, 255, 255), bold=False):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(xy, text, font=ImageFont.truetype(FONT_B if bold else FONT, size),
                             fill=color[::-1])
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _leaks(orig, out, gt):
    bad = []
    n = 0
    for kind, box in gt:
        r = detail_retention(orig, out, box)
        if r is None:
            continue
        n += 1
        if r > LEAK_CORR:
            bad.append((kind, box))
    return bad, n


def _encode(src: Path, dst: Path):
    ff = shutil.which("ffmpeg")
    if ff is None:
        shutil.move(src, dst)
        return
    subprocess.run([ff, "-v", "error", "-y", "-i", str(src), "-c:v", "libx264", "-preset", "slow",
                    "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)],
                   check=True)
    src.unlink()


def paint_identities_ids(img, pairs):
    """Như paint_identities nhưng trả thêm mã đối tượng cho từng vùng."""
    out = []
    for vid, det in pairs:
        for kind, box in paint_identities(img, [(vid, det)]):
            out.append((vid, kind, box))
    return out


def _mask_from(anon, shape) -> np.ndarray:
    m = getattr(anon, "last_mask", None)
    if m is not None:
        return m
    mask = np.zeros(shape[:2], np.uint8)          # bản tham chiếu v2.1 không giữ mask
    if anon.last_fallback:
        mask[:] = 1
        return mask
    for _k, (x1, y1, x2, y2) in anon.last_regions:
        mask[y1:y2, x1:x2] = 1
    return mask


def _visibility(mask, pairs):
    """(tỉ lệ diện tích thân đối tượng còn thấy, tỉ lệ điểm tiếp đất còn thấy)."""
    H, W = mask.shape
    vis, anchors, weights = [], [], []
    for _vid, d in pairs:
        x1, y1, x2, y2 = (int(round(v)) for v in d.bbox)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        vis.append(1.0 - float(mask[y1:y2, x1:x2].mean()))
        weights.append((x2 - x1) * (y2 - y1))
        ax, ay = (x1 + x2) // 2, min(H - 1, y2 - 1)
        anchors.append(0 if mask[ay, ax] else 1)
    return vis, anchors, weights


def _observable(out, bg, pairs, full: bool) -> list[int]:
    """Đối tượng còn THEO DÕI ĐƯỢC BẰNG MẮT trên video đã che không (1/0).

    Vùng khảm giữ màu trung bình nên xe/người vẫn hiện thành một khối khác nền và
    di chuyển được - đủ để người xem lại thấy quỹ đạo, dù không thấy chi tiết. Tiêu
    chí: >= 30% điểm ảnh trong bbox khác ảnh nền trống (> 25 mức xám) và trọng tâm
    các điểm đó lệch khỏi tâm bbox < 25% đường chéo. Frame che toàn khung = 0.
    """
    H, W = bg.shape[:2]
    diff = None if full else (
        np.abs(out.astype(np.int16) - bg.astype(np.int16)).max(axis=2) > 25)
    res = []
    for _vid, d in pairs:
        x1, y1, x2, y2 = (int(round(v)) for v in d.bbox)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        if diff is None:
            res.append(0)
            continue
        sub = diff[y1:y2, x1:x2]
        if sub.mean() < 0.30:
            res.append(0)
            continue
        ys, xs = np.nonzero(sub)
        err = np.hypot(xs.mean() - (x2 - x1) / 2, ys.mean() - (y2 - y1) / 2)
        res.append(int(err < 0.25 * np.hypot(x2 - x1, y2 - y1)))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--no-video", action="store_true", help="Chỉ tính số liệu")
    ap.add_argument("--out-dir", default=str(ROOT / "docs" / "assets"))
    ap.add_argument("--report", default=None)
    ap.add_argument("--profile", default="v22", choices=sorted(FlakyDetector.PROFILES),
                    help="mức lỗi detector mô phỏng (v22 = mô hình cũ, hụt ~25%%)")
    ap.add_argument("--versions", default="v2_0,v2_1,v2_1_nozones,v2_2",
                    help="các phiên bản cần đo (bỏ bớt để chạy nhanh, vd. v2_2)")
    args = ap.parse_args()
    tag = ("" if args.seed == 11 else f"_seed{args.seed}") + (
        "" if args.profile == "v22" else f"_{args.profile}")
    report_path = Path(args.report or ROOT / "data" / "outputs" / f"privacy_demo_report{tag}.json")

    W, H = 1280, 720
    fps = args.fps
    vehicles, _ = build_and_simulate(duration=args.duration + 5, seed=args.seed,
                                     arrival_rate=1.4, pedestrian_rate=0.35)
    renderer = SceneRenderer(W, H)
    bg_empty = renderer.render_frame([], 0.0)[0]          # nền trống (camera cố định)
    det = FlakyDetector(fps, profile=args.profile)
    dark = (int(14.5 * fps), int(15.5 * fps))

    versions = {
        # v2.0: đúng tham số của bản gốc (dải biển số 55-95%, đầu 28%).
        "v2_0": Anonymizer(PrivacyConfig(enabled=True, mode="legacy", method="gaussian",
                                         plate_band=(0.55, 0.95), face_ratio=0.28)),
        # v2.1: nguyên trạng bản đã bàn giao, kể cả vùng theo hiện trường (dải xa, mép).
        "v2_1": AnonymizerV21(v21_config(far_field_y=0.30, edge_band=0.02)),
        # v2.1 không dùng vùng theo hiện trường (chỉ đo số liệu, không lên video).
        "v2_1_nozones": AnonymizerV21(v21_config()),
        # v2.2: cấu hình mặc định, KHÔNG cần vùng theo hiện trường.
        "v2_2": Anonymizer(PrivacyConfig(enabled=True)),
    }
    wanted = set(args.versions.split(","))
    if not args.no_video:
        wanted |= {"v2_0", "v2_1", "v2_2"}          # video so sánh cần đủ ba cột
    versions = {k: v for k, v in versions.items() if k in wanted}
    label = {"v2_0": "v2.0: chỉ che theo bbox", "v2_1": "v2.1: fail-safe (che rộng)",
             "v2_2": "v2.2: vừa khít + lớp chuyển động"}
    safe = versions["v2_2"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    PW, PH = 640, 360
    HEAD, FOOT = 78, 52
    if not args.no_video:
        tmp_full = out_dir / "_privacy_demo.mp4"
        tmp_cmp = out_dir / "_privacy_demo_compare.mp4"
        w_full = cv2.VideoWriter(str(tmp_full), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        w_cmp = cv2.VideoWriter(str(tmp_cmp), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                (PW * 3, PH + HEAD + FOOT))

    acc = {k: {"regions": 0, "leaked": 0, "leak_frames": 0, "area": 0.0, "full": 0,
               "vis": [], "anchor": [], "wts": [], "obs": [],
               # v2.3: độ nhạy theo ngưỡng (C3), theo cỡ vùng (cỡ nhận dạng được), diện
               # tích che sau giai đoạn học nền.
               "leak_t": {0.25: 0, 0.5: 0}, "big_regions": 0, "big_leaked": 0,
               "area_steady": 0.0, "n_steady": 0} for k in versions}
    warm = PrivacyConfig().motion_warmup if hasattr(PrivacyConfig(), "motion_warmup") else 25
    leak_rows: list[dict] = []
    crops: list[np.ndarray] = []
    n_frames = int(args.duration * fps)
    status_hist = []
    seen_objects: set = set()
    for idx in range(n_frames):
        t = idx / fps
        img, pairs = renderer.render_frame(vehicles, t)
        gt = paint_identities_ids(img, pairs)
        seen_objects.update(vid for vid, _k, _b in gt)
        is_dark = dark[0] <= idx < dark[1]
        if is_dark:
            img = (img * 0.12).astype(np.uint8)
        bg_now = (bg_empty * 0.12).astype(np.uint8) if is_dark else bg_empty
        try:
            dets, status = det.detect(pairs, idx, dark=is_dark)
        except RuntimeError:
            dets, status = None, "crash"
        if is_dark:
            status = "dark"
        status_hist.append(status)
        detected_now = {id(d) for d in (dets or [])}

        outs = {}
        for key, anon in versions.items():
            o = anon.apply(img, dets if key != "v2_0" else (dets or []))
            if o is None:
                o = np.zeros_like(img)
            outs[key] = o
            mask = _mask_from(anon, img.shape)
            a = acc[key]
            a["area"] += float(mask.mean())
            if idx >= warm:
                a["area_steady"] += float(mask.mean())
                a["n_steady"] += 1
            a["full"] += bool(anon.last_fallback) if key != "v2_0" else 0
            vis, anc, wts = _visibility(mask, pairs)
            a["vis"] += vis
            a["anchor"] += anc
            a["wts"] += wts
            a["obs"] += _observable(o, bg_now, pairs,
                                    full=bool(anon.last_fallback) if key != "v2_0" else False)
            leaked_here = False
            for vid, kind, box in gt:
                r = detail_retention(img, o, box)
                if r is None:
                    continue
                a["regions"] += 1
                for thr in a["leak_t"]:
                    a["leak_t"][thr] += int(r > thr)
                # Cỡ nhận dạng được (theo mức "Recognise" của IEC 62676-4): mặt rộng
                # >= 20 px, biển số rộng >= 40 px (chữ cao ~8 px).
                big = (box[2] - box[0]) >= (20 if kind == "face" else 40)
                a["big_regions"] += int(big)
                if r <= LEAK_CORR:
                    continue
                a["big_leaked"] += int(big)
                a["leaked"] += 1
                leaked_here = True
                if key in ("v2_1", "v2_2"):
                    mech = "fallback_full" if anon.last_fallback else ",".join(sorted({
                        k for k, b in anon.last_regions
                        if not (b[2] <= box[0] or b[0] >= box[2] or b[3] <= box[1] or b[1] >= box[3])
                    })) or "none"
                    leak_rows.append({"version": key, "frame": idx, "t_s": round(t, 2),
                                      "object": vid, "kind": kind, "x": box[0], "y": box[1],
                                      "w": box[2] - box[0], "h": box[3] - box[1],
                                      "lighting": "dark" if is_dark else "normal",
                                      "detector": status, "mechanism_overlapping": mech,
                                      "retention": round(r, 3),
                                      "covered_frac": round(float(mask[box[1]:box[3], box[0]:box[2]].mean()), 3),
                                      "review": ""})
                    if key == "v2_2" and len(crops) < 48:
                        x1, y1, x2, y2 = box
                        pad = 12
                        cy1, cy2 = max(0, y1 - pad), min(H, y2 + pad)
                        cx1, cx2 = max(0, x1 - pad), min(W, x2 + pad)
                        pair = np.hstack([img[cy1:cy2, cx1:cx2], o[cy1:cy2, cx1:cx2]])
                        crops.append(cv2.resize(pair, (240, 80), interpolation=cv2.INTER_NEAREST))
            a["leak_frames"] += leaked_here

        if args.no_video:
            continue
        w_full.write(outs["v2_2"])
        canvas = np.full((PH + HEAD + FOOT, PW * 3, 3), 28, np.uint8)
        for col, key in enumerate(("v2_0", "v2_1", "v2_2")):
            p = outs[key].copy()
            anon = versions[key]
            for vid, kind, box in gt:
                r = detail_retention(img, outs[key], box)
                if r is not None and r > LEAK_CORR:
                    cv2.rectangle(p, (box[0] - 3, box[1] - 3), (box[2] + 3, box[3] + 3),
                                  (0, 0, 255), 3)
            canvas[HEAD:HEAD + PH, col * PW:(col + 1) * PW] = cv2.resize(
                p, (PW, PH), interpolation=cv2.INTER_AREA)
            a = acc[key]
            x0 = col * PW + 12
            _txt(canvas, (x0, 4), label[key], 18, bold=True)
            good = (120, 255, 160)
            bad = (120, 120, 255)
            _txt(canvas, (x0, 30), f"Vùng lộ: {a['leaked']}/{a['regions']}  ·  frame lộ: "
                 f"{a['leak_frames']}/{idx + 1}", 15, good if a["leaked"] < 30 else bad)
            area_now = float(_mask_from(anon, img.shape).mean())
            tag_full = "  ·  CHE TOÀN KHUNG" if (key != "v2_0" and anon.last_fallback) else ""
            _txt(canvas, (x0, 52), f"Diện tích che: {area_now * 100:4.1f}%  ·  frame che kín: "
                 f"{a['full']}{tag_full}", 15, bad if tag_full or area_now > 0.2 else good)
            if col:
                cv2.line(canvas, (col * PW, 0), (col * PW, PH + HEAD + FOOT), (90, 90, 90), 2)
        st = {"ok": "detector bình thường (hụt ngẫu nhiên ~25%, bbox lệch ±4 px)",
              "outage": "detector mất toàn bộ detection 0,5 s",
              "crash": "detector ném lỗi", "dark": "ánh sáng rất kém"}[status]
        _txt(canvas, (12, PH + HEAD + 6), f"t = {t:5.2f} s   ·   Tình huống: {st}", 16,
             (230, 230, 230))
        _txt(canvas, (12, PH + HEAD + 28),
             "Khung đỏ = biển số/khuôn mặt còn giữ chi tiết theo phép đo. Biển số \"SIM-xxx\" "
             "và khuôn mặt đều là GIẢ, vẽ trên cảnh mô phỏng.", 13, (180, 180, 180))
        w_cmp.write(canvas)

    if not args.no_video:
        w_full.release()
        w_cmp.release()
        full = out_dir / "privacy_demo.mp4"
        cmp_ = out_dir / "privacy_demo_compare.mp4"
        _encode(tmp_full, full)
        _encode(tmp_cmp, cmp_)
        # Cả hai video dựng từ cảnh do chính script này vẽ (biển số, khuôn mặt giả):
        # dấu "mô phỏng" do trình mô phỏng ký (F8). Thống kê che vẫn ghi trong dấu.
        write_marker(full, safe.cfg, {**safe.stats, "note": "cảnh mô phỏng đã che bằng v2.2+"},
                     synthetic=True)
        write_marker(cmp_, safe.cfg, {"note": "video so sánh trên cảnh mô phỏng"},
                     synthetic=True)

    def summary(a):
        return {
            "regions": a["regions"], "leaked_regions": a["leaked"],
            "leak_rate_regions": round(a["leaked"] / a["regions"], 4) if a["regions"] else 0.0,
            "leaked_frames": a["leak_frames"],
            "leak_rate_frames": round(a["leak_frames"] / n_frames, 4),
            "mean_masked_area": round(a["area"] / n_frames, 4),
            "full_frame_frames": a["full"],
            "mean_object_visible": round(float(np.mean(a["vis"])), 4) if a["vis"] else None,
            "area_weighted_object_visible": round(float(np.average(a["vis"], weights=a["wts"])), 4)
            if a["vis"] else None,
            "anchor_visible_rate": round(float(np.mean(a["anchor"])), 4) if a["anchor"] else None,
            "trajectory_observable_rate": round(float(np.mean(a["obs"])), 4) if a["obs"] else None,
            "mean_masked_area_after_warmup": round(a["area_steady"] / a["n_steady"], 4)
            if a["n_steady"] else None,
            "leaked_regions_at_thr": {str(t): n for t, n in a["leak_t"].items()},
            "recognisable_size_regions": a["big_regions"],
            "recognisable_size_leaked": a["big_leaked"],
        }

    report = {
        "scene": {"duration_s": args.duration, "fps": fps, "frames": n_frames,
                  "seed": args.seed, "resolution": [W, H],
                  "note": "Cảnh mô phỏng, biển số/khuôn mặt giả; nhãn vùng nhạy cảm chính xác."},
        "detector_faults": {k: status_hist.count(k) for k in ("ok", "outage", "crash", "dark")},
        "leak_threshold": LEAK_CORR,
        "detector_profile": {"name": args.profile, **det.p},
        **{name: summary(acc[key]) for key, name in (
            ("v2_0", "v2_0"), ("v2_1", "v2_1_with_site_zones"),
            ("v2_1_nozones", "v2_1_no_zones"), ("v2_2", "v2_2_default")) if key in acc},
        "v2_2_leaked_objects": sorted({r["object"] for r in leak_rows if r["version"] == "v2_2"}),
        "v2_2_objects_total": len(seen_objects),
        "v2_2_stats": safe.stats,
        "metrics_note": ("mean_masked_area: tỉ lệ diện tích khung bị che (trung bình); "
                         "mean_object_visible: tỉ lệ diện tích bbox đối tượng còn nhìn thấy (trung bình theo đối tượng - "
                         "xe nhỏ ở xa kéo số này xuống vì vùng che có cạnh tối thiểu); "
                         "area_weighted_object_visible: như trên nhưng tính theo diện tích; "
                         "anchor_visible_rate: tỉ lệ điểm tiếp đất (đáy giữa bbox) không bị che; "
                         "trajectory_observable_rate: tỉ lệ (đối tượng, frame) mà trên video ĐÃ CHE "
                         "đối tượng vẫn hiện thành khối khác nền đúng vị trí (vùng khảm giữ màu "
                         "trung bình) - tức người xem vẫn theo dõi được quỹ đạo."),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = report_path.with_name(f"privacy_demo_leaks{tag}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        cols = ["version", "frame", "t_s", "object", "kind", "x", "y", "w", "h", "lighting",
                "detector", "mechanism_overlapping", "retention", "covered_frac", "review"]
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(leak_rows)
    crop_path = report_path.with_name(f"privacy_demo_leaks_v22{tag}.jpg")
    if crops:
        rows = [np.hstack(crops[i:i + 4] + [np.zeros_like(crops[0])] * (4 - len(crops[i:i + 4])))
                for i in range(0, len(crops), 4)]
        cv2.imwrite(str(crop_path), np.vstack(rows))
    elif crop_path.exists():
        crop_path.unlink()                    # không còn vùng nào bị đánh dấu: xoá ảnh cũ
    print(json.dumps({k: report[k] for k in ("v2_0", "v2_1_with_site_zones", "v2_2_default",
                                             "detector_faults") if k in report},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
