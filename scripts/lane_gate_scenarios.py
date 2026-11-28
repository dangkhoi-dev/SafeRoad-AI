"""Kiểm tra cổng cùng làn trên các tình huống có đáp án (góp ý mục 4).

    python scripts/lane_gate_scenarios.py --out data/outputs/lane_gate_scenarios.json

Không cần video hay trọng số: quỹ đạo THẬT của hai xe được sinh bằng động học
(đơn vị mét, giây), cộng nhiễu vị trí có tương quan theo thời gian (giống bbox
rung), rồi đi qua ĐÚNG các bước của pipeline sau tracking: TrajectoryProcessor
(làm mượt + vận tốc) → ConflictDetector (episode, cổng cùng làn, PET, gộp).

Mỗi tình huống chạy 3 biến thể trên cùng đầu vào và cùng seed:

* ``no_gate``  : tắt cổng cùng làn (hành vi trước khi thêm cổng);
* ``gate``     : cổng cùng làn của v2.0/2.1 (góc < 30°, rẽ ≤ 45°/s, lệch ngang ≥ 1,75 m ⇒ chặn);
* ``gate_cutin``: cổng + ngoại lệ nhập làn của v2.2 (lệch ngang đang thu hẹp đủ nhanh).

Với mỗi lần chạy ghi: có cảnh báo không, ``t_open`` (overlay bắt đầu tô cảnh báo),
``t`` (đỉnh), ``t_emit`` (lúc sự kiện được chốt và ghi vào kết quả), cùng mốc
"sớm nhất về lý thuyết" tính trên quỹ đạo thật (TTC thật < 3 s lần đầu).

Giới hạn: đây là kiểm thử có đáp án trên quỹ đạo tổng hợp, không thay cho video
thật. Mô hình nhiễu gần/xa camera (σ tăng theo bình phương khoảng cách) là GIẢ
ĐỊNH, chọn theo bậc độ lớn của sai số leave-one-out hiệu chuẩn đại lộ (0,74 m).
Tham số ngoại lệ nhập làn chỉ được chọn trên seed phát triển (0-29); số liệu báo
cáo lấy trên seed kiểm tra (100-139) chưa dùng khi chọn.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saferoad.config import Config  # noqa: E402
from saferoad.conflict.detector import ConflictDetector  # noqa: E402
from saferoad.conflict.indicators import (  # noqa: E402
    lateral_offset,
    surface_gap,
    time_to_collision,
)
from saferoad.geometry.trajectory import TrajectoryProcessor  # noqa: E402
from saferoad.types import Track, TrackState, VehicleClass  # noqa: E402

CAR, MOTO = VehicleClass.CAR, VehicleClass.MOTORCYCLE
DEV_SEEDS = list(range(0, 30))
TEST_SEEDS = list(range(100, 140))


# --------------------------------------------------------------------------- #
# Quỹ đạo thật
# --------------------------------------------------------------------------- #
def smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


@dataclass
class Vehicle:
    cls: VehicleClass
    x0: float                    # lệch ngang ban đầu (m)
    y0: float                    # vị trí dọc ban đầu (m)
    v0: float                    # tốc độ dọc (m/s)
    #: (t_bắt_đầu, gia_tốc) - phanh/tăng tốc từ thời điểm đó, tốc độ không âm.
    accel: list[tuple[float, float]] = field(default_factory=list)
    #: (t_bắt_đầu, thời_lượng, x_đích) - đổi làn theo smoothstep.
    lateral: list[tuple[float, float, float]] = field(default_factory=list)

    def sample(self, t: np.ndarray) -> np.ndarray:
        """Trả về mảng (n, 2) vị trí tâm xe (x, y) tại các mốc ``t`` (lưới đều)."""
        dt = t[1] - t[0]
        a = np.zeros_like(t)
        for ts, acc in self.accel:
            a = np.where(t >= ts, acc, a)
        v = np.empty_like(t)
        v[0] = self.v0
        for i in range(1, len(t)):
            v[i] = max(0.0, v[i - 1] + a[i - 1] * dt)
        y = self.y0 + np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
        x = np.full_like(t, self.x0)
        for ts, dur, x1 in self.lateral:
            x = x + (x1 - x[np.searchsorted(t, ts)]) * smoothstep((t - ts) / dur)
        return np.stack([x, y], axis=1)


FINE_DT = 1.0 / 600.0


def true_states(veh: Vehicle, t_end: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(0.0, t_end + 1e-9, FINE_DT)
    p = veh.sample(t)
    v = np.gradient(p, FINE_DT, axis=0)
    return t, p, v


def _st(p, v, t=0.0, fi=0) -> TrackState:
    return TrackState(frame_idx=fi, t=t, bbox=(0, 0, 1, 1), anchor=(0.0, 0.0),
                      ground=(float(p[0]), float(p[1])), velocity=(float(v[0]), float(v[1])))


def truth_summary(a: Vehicle, b: Vehicle, t_end: float, ttc_thr: float = 3.0) -> dict:
    """Mốc thật: TTC < 3 s lần đầu, khoảng cách nhỏ nhất, thời điểm vào < 1,75 m lệch ngang."""
    t, pa, va = true_states(a, t_end)
    _, pb, vb = true_states(b, t_end)
    step = 10                                  # 60 Hz là đủ cho mốc thật
    first_ttc = first_lat = None
    min_gap, t_min_gap, min_ttc = math.inf, None, math.inf
    for i in range(0, len(t), step):
        sa, sb = _st(pa[i], va[i]), _st(pb[i], vb[i])
        ttc = time_to_collision(sa, sb, a.cls, b.cls, 6.0)
        gap = surface_gap(sa, sb, a.cls, b.cls)
        min_ttc = min(min_ttc, ttc)
        if ttc < ttc_thr and first_ttc is None:
            first_ttc = float(t[i])
        if lateral_offset(sa, sb) < 1.75 and first_lat is None:
            first_lat = float(t[i])
        if gap < min_gap:
            min_gap, t_min_gap = gap, float(t[i])
    return {"t_first_ttc_lt3": first_ttc, "t_first_lateral_lt_1_75": first_lat,
            "min_gap_m": round(min_gap, 3), "t_min_gap": t_min_gap,
            "min_ttc_s": None if math.isinf(min_ttc) else round(min_ttc, 3)}


# --------------------------------------------------------------------------- #
# Đưa quỹ đạo qua pipeline sau tracking
# --------------------------------------------------------------------------- #
class _GroundOnly(TrajectoryProcessor):
    """Giữ nguyên toạ độ mặt đất đã cho (bỏ bước chiếu bbox → mặt đất)."""

    def project_state(self, state, cls, heading):  # noqa: D401
        return None


def ar1_noise(n: int, fps: float, sigma, rng: np.random.Generator, tau: float = 0.3) -> np.ndarray:
    """Nhiễu 2D tương quan theo THỜI GIAN (τ giây) - cùng bản chất vật lý ở mọi FPS."""
    rho = math.exp(-1.0 / (fps * tau))
    e = np.zeros((n, 2))
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), (n,))
    w = rng.standard_normal((n, 2))
    for i in range(n):
        prev = e[i - 1] if i else w[0] * sig[0]
        e[i] = rho * prev + math.sqrt(1 - rho * rho) * sig[i] * w[i]
    return e


@dataclass
class RunSpec:
    fps: float = 30.0
    t_end: float = 9.0
    sigma: float | Callable[[np.ndarray], np.ndarray] = 0.15   # m, hoặc hàm của y
    lateral_scale: float = 1.0          # sai số tỉ lệ ngang của hiệu chuẩn
    occlude_b: tuple[float, float] | None = None   # khoảng mất dấu xe B
    id_switch_b: float | None = None    # thời điểm xe B đổi ID


def run_pipeline(a: Vehicle, b: Vehicle, spec: RunSpec, variant: str, seed: int,
                 base_cfg: Config) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cc = cfg.conflict
    cc.analysis_region_px = []
    cc.same_lane_gate = variant != "no_gate"
    cc.lane_gate_cutin_s = CUTIN_S if variant == "gate_cutin" else 0.0
    cc.lane_gate_cutin_min_speed = CUTIN_MIN_SPEED
    det = ConflictDetector(cc)
    traj = _GroundOnly(None, cfg.homography, cfg.tracking)

    n = int(spec.t_end * spec.fps)
    t = np.arange(n) / spec.fps
    pa, pb = a.sample_at(t), b.sample_at(t)
    rng = np.random.default_rng(seed)
    sig_a = spec.sigma(pa[:, 1]) if callable(spec.sigma) else spec.sigma
    sig_b = spec.sigma(pb[:, 1]) if callable(spec.sigma) else spec.sigma
    pa = pa + ar1_noise(n, spec.fps, sig_a, rng)
    pb = pb + ar1_noise(n, spec.fps, sig_b, rng)
    pa[:, 0] *= spec.lateral_scale
    pb[:, 0] *= spec.lateral_scale

    ta, tb = Track(1, a.cls), Track(2, b.cls)
    tb2 = Track(3, b.cls)
    events = []
    gate_blocked_frames = 0
    for i in range(n):
        ti = float(t[i])
        live = [ta]
        ta.history.append(_st(pa[i], (0.0, 0.0), ti, i))
        traj.process(ta)
        visible_b = not (spec.occlude_b and spec.occlude_b[0] <= ti < spec.occlude_b[1])
        if visible_b:
            tr = tb2 if (spec.id_switch_b is not None and ti >= spec.id_switch_b) else tb
            tr.history.append(_st(pb[i], (0.0, 0.0), ti, i))
            traj.process(tr)
            live.append(tr)
        before = det.gate_log["blocked"]
        events += det.update(live, i, ti)
        gate_blocked_frames += det.gate_log["blocked"] - before
    events += det.flush(now=float(t[-1]))
    ev = min(events, key=lambda e: (e.ttc if e.ttc is not None else 99.0), default=None)
    return {
        "alert": bool(events),
        "n_events": len(events),
        "t_open": None if ev is None else ev.t_open,
        "t_peak": None if ev is None else ev.t,
        "t_emit": None if ev is None else ev.t_emit,
        "ttc": None if ev is None else ev.ttc,
        "gap": None if ev is None else ev.gap,
        "type": None if ev is None else ev.conflict_type.value,
        "gate_blocked_frames": gate_blocked_frames,
        "cutin_exempt_frames": det.gate_log["cutin_exempt"],
        "funnel": det.funnel.to_dict(),
    }


def _sample_at(self: Vehicle, t: np.ndarray) -> np.ndarray:
    tf, p, _v = true_states(self, float(t[-1]) + 0.05)
    return np.stack([np.interp(t, tf, p[:, 0]), np.interp(t, tf, p[:, 1])], axis=1)


Vehicle.sample_at = _sample_at          # type: ignore[attr-defined]

CUTIN_S = 1.0          # chọn trên seed phát triển (lane_gate_cutin_tuning_dev_trend.json)
CUTIN_MIN_SPEED = 1.0


# --------------------------------------------------------------------------- #
# Tình huống
# --------------------------------------------------------------------------- #
def tune_brake(make: Callable[[float], tuple[Vehicle, Vehicle]], lo: float, hi: float,
               target_gap: float = 0.8, t_end: float = 9.0) -> float:
    """Chọn thời điểm xe sau bắt đầu phanh để khoảng cách nhỏ nhất thật ≈ target_gap."""
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        g = truth_summary(*make(mid), t_end)["min_gap_m"]
        if g > target_gap:
            lo = mid
        else:
            hi = mid
    return lo


def scen_parallel(rel: float = 3.5, lat: float = 2.4, y_base: float = 20.0):
    """S1 - xe máy vượt song song ở làn/làn xe máy kề bên, không ai đổi làn."""
    a = Vehicle(CAR, 0.0, y_base, 12.0)
    b = Vehicle(MOTO, lat, y_base - 8.0, 12.0 + rel)
    return a, b


def scen_cutin(merge_dur: float, lat0: float = 3.0, lat1: float = 0.0, y_base: float = 20.0,
               t_merge: float = 1.0, decel: float = -7.0):
    """S2 - xe máy (8 m/s) ở làn kề, cách 14 m phía trước, nhập dần vào làn của ô tô
    (13,5 m/s); ô tô phanh muộn nhất có thể để khoảng cách nhỏ nhất thật ≈ 0,8 m.
    Không nhiễu, bản không cổng phát hiện ca này - nên ca nào bị mất là do cổng."""
    def make(t_brake: float):
        a = Vehicle(CAR, 0.0, y_base, 13.5, accel=[(t_brake, decel)])
        b = Vehicle(MOTO, lat0, y_base + 14.0, 8.0, lateral=[(t_merge, merge_dur, lat1)])
        return a, b
    tb = tune_brake(make, t_merge, t_merge + merge_dur + 3.0)
    return make(tb)


def scen_lead_brake(lat: float = 0.0, y_base: float = 20.0, decel_b: float = -6.0):
    """S3 - cùng làn, xe trước phanh gấp, xe sau phản ứng muộn (bám đuôi nguy hiểm)."""
    def make(t_brake: float):
        a = Vehicle(CAR, 0.0, y_base, 14.0, accel=[(t_brake, -6.5)])
        b = Vehicle(MOTO if lat else CAR, lat, y_base + 16.0, 14.0, accel=[(1.5, decel_b)])
        return a, b
    tb = tune_brake(make, 1.5, 6.0)
    return make(tb)


def scen_swerve(y_base: float = 20.0):
    """S4 - xe máy rẽ gấp (≈ 0,8 s) từ làn kề cắt ngang đầu ô tô."""
    def make(t_brake: float):
        a = Vehicle(CAR, 0.0, y_base, 12.0, accel=[(t_brake, -7.0)])
        b = Vehicle(MOTO, 3.2, y_base + 8.0, 9.0, lateral=[(2.0, 0.8, -0.5)])
        return a, b
    tb = tune_brake(make, 2.0, 5.5)
    return make(tb)


VARIANTS = ("no_gate", "gate", "gate_cutin")


def run_many(a: Vehicle, b: Vehicle, spec: RunSpec, seeds: list[int], cfg: Config) -> dict:
    truth = truth_summary(a, b, spec.t_end)
    out = {"truth": truth}
    for var in VARIANTS:
        runs = [run_pipeline(a, b, spec, var, s, cfg) for s in seeds]
        hit = [r for r in runs if r["alert"]]
        t1 = truth["t_first_ttc_lt3"]
        open_lag = [r["t_open"] - t1 for r in hit if t1 is not None and r["t_open"] is not None]
        emit_lag = [r["t_emit"] - r["t_peak"] for r in hit if r["t_emit"] is not None]
        tmin = truth["t_min_gap"]
        open_before_closest = [r["t_open"] <= tmin for r in hit if tmin is not None]
        out[var] = {
            "alert_rate": round(len(hit) / len(runs), 3),
            "n_runs": len(runs),
            "n_alert": len(hit),
            "mean_events_per_run": round(float(np.mean([r["n_events"] for r in runs])), 2),
            "open_lag_vs_true_ttc3_s": _stats(open_lag),
            "open_before_closest_point": (round(sum(open_before_closest) / len(hit), 3)
                                          if hit else None),
            "emit_minus_peak_s": _stats(emit_lag),
            "mean_gate_blocked_frames": round(float(np.mean([r["gate_blocked_frames"] for r in runs])), 1),
        }
    return out


def _stats(x: list[float]) -> dict | None:
    if not x:
        return None
    a = np.asarray(x)
    return {"median": round(float(np.median(a)), 2), "p90": round(float(np.percentile(a, 90)), 2),
            "min": round(float(a.min()), 2), "max": round(float(a.max()), 2)}


def far_sigma(y):
    """GIẢ ĐỊNH nhiễu tăng theo bình phương khoảng cách tới camera:
    0,10 m ở 5 m → 0,22 m ở 25 m → 0,48 m ở 45 m → 0,78 m ở 60 m."""
    return 0.10 + 0.17 * (np.asarray(y) / 30.0) ** 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "street.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "outputs" / "lane_gate_scenarios.json"))
    ap.add_argument("--seeds", choices=("dev", "test"), default="test")
    ap.add_argument("--quick", action="store_true", help="ít seed hơn (kiểm tra nhanh)")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    seeds = DEV_SEEDS if args.seeds == "dev" else TEST_SEEDS
    if args.quick:
        seeds = seeds[:8]
    res: dict = {"seeds": args.seeds, "n_seeds": len(seeds), "config": args.config,
                 "cutin_params": {"lane_gate_cutin_s": CUTIN_S,
                                  "lane_gate_cutin_min_speed": CUTIN_MIN_SPEED},
                 "conflict_config": {k: getattr(cfg.conflict, k) for k in (
                     "ttc_threshold", "pet_threshold", "min_rel_speed", "proximity_gate",
                     "angle_rear_end", "lateral_half_width_m", "horizon")},
                 "scenarios": {}}
    S = res["scenarios"]

    def log(name):
        r = S[name]
        print(f"{name:40s} " + "  ".join(
            f"{v}: {r[v]['alert_rate']:.2f}" + (f" (open {r[v]['open_lag_vs_true_ttc3_s']['median']:+.2f}s)"
                                                 if r[v]["open_lag_vs_true_ttc3_s"] else "")
            for v in VARIANTS), flush=True)

    # S1 song song - nhiễu trung bình và nhiễu lớn
    for sig in (0.15, 0.35):
        for lat in (2.4, 3.5):
            name = f"S1_parallel_lat{lat}_sigma{sig}"
            S[name] = run_many(*scen_parallel(lat=lat), RunSpec(sigma=sig), seeds, cfg)
            log(name)
    # S2 nhập làn - quét thời lượng nhập làn và lệch ban đầu
    for lat0 in (2.5, 3.5):
        for dur in (1.5, 2.5, 4.0):
            name = f"S2_cutin_lat{lat0}_dur{dur}"
            S[name] = run_many(*scen_cutin(dur, lat0=lat0), RunSpec(sigma=0.15), seeds, cfg)
            log(name)
            name = f"S2_cutin_lat{lat0}_dur{dur}_noisefree"
            S[name] = run_many(*scen_cutin(dur, lat0=lat0), RunSpec(sigma=0.0), seeds[:1], cfg)
            log(name)
    # S3 bám đuôi cùng làn - thẳng hàng và xe máy lệch mép làn
    for lat in (0.0, 1.0, 1.3):
        for sig in (0.15, 0.35):
            name = f"S3_leadbrake_lat{lat}_sigma{sig}"
            S[name] = run_many(*scen_lead_brake(lat=lat), RunSpec(sigma=sig), seeds, cfg)
            log(name)
    # S4 rẽ gấp - sạch / mất dấu 0,4 s / đổi ID giữa lúc rẽ
    a, b = scen_swerve()
    for name, spec in (("S4_swerve_clean", RunSpec(sigma=0.15)),
                       ("S4_swerve_occluded_0.4s", RunSpec(sigma=0.15, occlude_b=(2.3, 2.7))),
                       ("S4_swerve_id_switch", RunSpec(sigma=0.15, id_switch_b=2.4))):
        S[name] = run_many(a, b, spec, seeds, cfg)
        log(name)
    # S5 cùng quỹ đạo vật lý, đổi FPS
    for fps in (10, 15, 25, 30):
        name = f"S5_fps{fps}_cutin_dur2.5"
        S[name] = run_many(*scen_cutin(2.5), RunSpec(fps=fps, sigma=0.15), seeds, cfg)
        log(name)
        name = f"S5_fps{fps}_leadbrake"
        S[name] = run_many(*scen_lead_brake(), RunSpec(fps=fps, sigma=0.15), seeds, cfg)
        log(name)
    # S6 gần / xa camera (nhiễu theo khoảng cách) + sai số tỉ lệ ngang ±7 %
    for yb in (5.0, 25.0, 45.0, 60.0):
        # σ cố định theo khoảng cách tới camera tại nơi xảy ra tình huống.
        sig = float(far_sigma(yb))
        name = f"S6_y{int(yb)}_sigma{sig:.2f}_leadbrake_lat1.0"
        S[name] = run_many(*scen_lead_brake(lat=1.0), RunSpec(sigma=sig), seeds, cfg)
        log(name)
        name = f"S6_y{int(yb)}_sigma{sig:.2f}_parallel_lat2.4"
        S[name] = run_many(*scen_parallel(lat=2.4), RunSpec(sigma=sig), seeds, cfg)
        log(name)
    for sc in (0.93, 1.07):
        name = f"S6_lateral_scale{sc}_leadbrake_lat1.3"
        S[name] = run_many(*scen_lead_brake(lat=1.3), RunSpec(sigma=0.15, lateral_scale=sc), seeds, cfg)
        log(name)
        name = f"S6_lateral_scale{sc}_parallel_lat2.4"
        S[name] = run_many(*scen_parallel(lat=2.4), RunSpec(sigma=0.15, lateral_scale=sc), seeds, cfg)
        log(name)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False),
                              encoding="utf-8")
    print(f"✓ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
