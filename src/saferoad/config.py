"""Cấu hình pipeline - nạp từ YAML, có giá trị mặc định an toàn.

Toàn bộ ngưỡng kỹ thuật (TTC, PET, trọng số Risk Score...) đều nằm ở đây chứ
không rải rác trong code, để khi hiệu chỉnh theo hiện trường chỉ phải sửa 1 file.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DetectionConfig:
    """Tham số cho khối detection."""

    weights: str = "models/yolo11n.pt"
    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.45
    device: str = "cpu"          # "cpu" | "cuda:0" | "mps"
    #: Độ chính xác số học khi suy luận: None = FP32 (mặc định, an toàn trên
    #: CPU), 16 = FP16, 8 = INT8. Ultralytics đã bỏ cờ ``half`` để chuyển sang
    #: ``quantize``; giữ giá trị ở dạng số để không phải đổi lại khi nâng cấp.
    quantize: int | None = None
    max_det: int = 300
    #: Bỏ qua bbox nhỏ hơn ngưỡng này (pixel²). Đối tượng nhỏ hơn ~150 px² nằm
    #: quá xa camera: sai số vị trí vài pixel đã làm vận tốc ước lượng sai hàng
    #: mét/giây, nên TTC tính từ đó chỉ sinh báo động giả. Lọc ở đây giúp cả
    #: tracking lẫn conflict ổn định hơn nhiều so với việc cố xử lý chúng.
    min_box_area: float = 150.0
    #: "yolo"   - chạy detector một lượt trên cả khung hình (nhanh nhất)
    #: "tiled"  - cắt khung hình thành lưới ô chồng lấn và chạy trên từng ô ở độ
    #:            phân giải gốc, rồi gộp lại. Chậm hơn nhiều lần nhưng bắt được
    #:            vật thể nhỏ ở xa mà lượt toàn khung bỏ sót - cần cho camera
    #:            hạ tầng đặt cao.
    #: "replay" - phát lại detection có sẵn (dùng khi đánh giá trên mô phỏng)
    backend: str = "yolo"
    #: Chỉ dùng khi backend = "tiled".
    tile_rows: int = 2
    tile_cols: int = 3
    #: Tỉ lệ chồng lấn giữa các ô kề nhau. Không có chồng lấn thì vật thể nằm
    #: đúng trên đường cắt sẽ bị xẻ đôi và không ô nào nhận ra nó.
    tile_overlap: float = 0.25
    #: Có chạy thêm một lượt trên toàn khung hình hay không. Ô nhỏ bỏ sót vật
    #: thể lớn hơn chính nó, nên lượt toàn khung bù lại phần đó.
    tile_full_frame: bool = True
    #: Ngưỡng IoU khi gộp kết quả của các ô - hai ô kề nhau nhìn thấy cùng một
    #: vật trong vùng chồng lấn sẽ cho hai hộp gần trùng.
    tile_merge_iou: float = 0.55
    #: Detector phát lại (chỉ dùng cho mô phỏng): độ lệch chuẩn nhiễu bbox (px),
    #: tỉ lệ bỏ sót và seed. Đặt ở cấu hình thay vì rải trong mã để lệnh ``run``
    #: và lệnh ``evaluate`` chắc chắn dùng cùng một chuỗi detection - trước đây
    #: hai lệnh dùng hai seed khác nhau nên dashboard hiện 214 sự kiện còn báo
    #: cáo đánh giá chấm 211.
    replay_noise_px: float = 1.5
    replay_miss_rate: float = 0.03
    replay_seed: int = 17


@dataclass
class TrackingConfig:
    """Tham số ByteTrack + Kalman."""

    track_high_thresh: float = 0.50   # ngưỡng "high score" cho vòng ghép 1
    track_low_thresh: float = 0.10    # ngưỡng "low score" cho vòng ghép 2
    new_track_thresh: float = 0.55    # ngưỡng khởi tạo track mới
    match_thresh: float = 0.80        # ngưỡng IoU-distance khi ghép
    track_buffer: int = 30            # số frame giữ track khi mất dấu
    min_hits: int = 3                 # số lần khớp trước khi track được confirm
    #: Hệ số làm mượt vận tốc (EMA). Càng nhỏ càng mượt nhưng càng trễ.
    velocity_alpha: float = 0.35
    #: Số mẫu tối thiểu trước khi tin vào vector vận tốc.
    min_states_for_velocity: int = 3
    #: Kẹp vận tốc về 0 cho đối tượng đứng yên: nếu quãng dịch chuyển ròng trong
    #: ``stationary_window_s`` giây chia cho thời gian đó nhỏ hơn
    #: ``stationary_speed`` (m/s) thì coi là đứng yên (giữ nguyên hướng thân xe
    #: lần cuối còn chạy). Ở xa camera, bbox của xe đỗ rung vài pixel = hơn một
    #: mét, đủ để ước lượng ra vận tốc vài m/s và sinh cảnh báo giả giữa hai xe
    #: đang đứng trong hàng chờ. 0 = tắt (mặc định, giữ nguyên benchmark mô phỏng).
    stationary_speed: float = 0.0
    stationary_window_s: float = 2.0


@dataclass
class HomographyConfig:
    """Quy đổi toạ độ ảnh sang mặt đất.

    ``image_points`` và ``world_points`` là 4 cặp điểm tương ứng. Khi không có
    calibration thực địa, đặt ``fallback_scale`` (mét trên mỗi pixel) để pipeline
    vẫn chạy được - kết quả TTC khi đó chỉ mang tính tương đối.
    """

    image_points: list[list[float]] = field(default_factory=list)
    world_points: list[list[float]] = field(default_factory=list)
    fallback_scale: float = 0.05      # 1 px ≈ 5 cm (giá trị an toàn cho cam ~12 m)
    #: Làm mượt quỹ đạo mặt đất bằng cửa sổ trung bình trượt.
    smooth_window: int = 5
    #: Kích thước khung hình [rộng, cao] lúc lấy điểm hiệu chuẩn. Có giá trị thì
    #: pipeline từ chối chạy video khác độ phân giải (homography theo pixel sẽ sai
    #: mà không báo). Rỗng = chỉ kiểm tra các điểm mốc nằm trong khung hình.
    frame_size: list[int] = field(default_factory=list)


@dataclass
class ConflictConfig:
    """Ngưỡng phát hiện xung đột - bám theo poster SafeRoad AI."""

    ttc_threshold: float = 3.0        # giây; TTC < 3.0s ⇒ ứng viên conflict
    pet_threshold: float = 1.5        # giây; PET < 1.5s ⇒ ứng viên conflict
    #: Chỉ xét cặp cách nhau dưới ngưỡng này (m) để giảm O(n²).
    max_pair_distance: float = 30.0
    #: Tốc độ tiếp cận tối thiểu (m/s). Đây là thứ phân biệt xung đột thật với
    #: dòng xe bám đuôi bình thường: hai xe nối đuôi cùng tốc độ có TTC rất nhỏ
    #: nhưng vận tốc tương đối ~0, và đó không phải tình huống nguy hiểm.
    min_rel_speed: float = 3.0
    #: Khoảng cách mặt-tới-mặt (m) mà cặp xe phải thực sự đạt tới thì mới ghi
    #: nhận là near-miss. Chỉ dựa vào TTC là chưa đủ - TTC là một *phép ngoại
    #: suy*, còn đây là kiểm chứng rằng hai xe đã thật sự đến sát nhau.
    proximity_gate: float = 3.0
    #: Cổng cùng làn: với cặp đi gần song song (góc tiếp cận dưới
    #: ``angle_rear_end``, đúng vùng góc của kiểu đâm đuôi), chỉ tính là xung đột
    #: khi lệch ngang nhỏ hơn ``lateral_half_width_m``. Hai xe song song ở làn kề
    #: có góc ≈ 0° nhưng lệch ngang khoảng một làn - trước đây bị gọi là đâm đuôi.
    #: Ca rẽ / tạt đầu (góc lớn hơn, hoặc một xe đang đổi hướng nhanh hơn 45°/s)
    #: không qua cổng này vì "cùng làn" không còn
    #: nghĩa; chúng vẫn do TTC/PET quyết định. Nửa bề rộng làn 3,5 m là giá trị đã
    #: giả định khi hiệu chuẩn homography, không dò theo dữ liệu đánh giá.
    same_lane_gate: bool = True
    lateral_half_width_m: float = 1.75
    #: Ngoại lệ nhập làn cho cổng cùng làn (v2.2): cặp đang lệch ngang ≥ nửa làn
    #: nhưng khoảng lệch thu hẹp đủ nhanh để dưới nửa làn trong
    #: ``lane_gate_cutin_s`` giây tới thì KHÔNG bị chặn. 0 = tắt (hành vi v2.0/2.1).
    lane_gate_cutin_s: float = 0.0
    #: Tốc độ thu hẹp lệch ngang tối thiểu (m/s) để coi là đang nhập làn - lọc
    #: rung vị trí của track khi hai xe chạy song song.
    lane_gate_cutin_min_speed: float = 0.5
    #: Cách đo xu hướng thu hẹp: "trend" = lệch ngang giảm liên tục trong
    #: ``lane_gate_cutin_window_s`` giây gần nhất (đo trên lịch sử track, bền với
    #: rung hơn); "velocity" = từ vận tốc tức thời (nhạy hơn, nhiều báo nhầm hơn).
    lane_gate_cutin_mode: str = "trend"
    lane_gate_cutin_window_s: float = 0.6
    #: Tốc độ tối thiểu của ít nhất một đối tượng (m/s) - lọc xe đang dừng.
    min_abs_speed: float = 0.8
    #: Khoảng thời gian tối thiểu giữa hai lần ghi cùng một cặp (giây) -
    #: chống việc một near-miss bị đếm thành hàng chục sự kiện.
    dedup_window: float = 3.0
    #: Giới hạn thời gian mô phỏng tiến để tìm điểm giao (giây).
    horizon: float = 6.0
    #: --- PET đo từ quỹ đạo (xem saferoad.conflict.encroachment) ----------- #
    #: Dùng PET đo được để CHỐT sự kiện. Tắt đi thì quay về chỉ dùng PET ngoại
    #: suy - giữ lại để bảng ablation đo được đóng góp của bước này.
    use_measured_pet: bool = True
    #: Lấy lịch sử quỹ đạo từ bao nhiêu giây trước khi episode mở để đo PET.
    pet_lookback_s: float = 4.0
    #: Chờ tối đa bao lâu (giây) sau khi episode kết thúc để xe sau đi vào vùng
    #: xung đột. Quá thời gian này thì chốt với PET ngoại suy.
    pet_max_wait_s: float = 4.0
    #: Góc cắt tối thiểu (độ) để PET có nghĩa; nhỏ hơn là song song/cùng làn.
    pet_min_angle: float = 20.0
    #: Bỏ qua cặp hai người đi bộ - cùng quy ước với nhãn chuẩn (protocol v2):
    #: người đi bộ tự né nhau ở tốc độ thấp, mô hình hình tròn không tả được.
    ignore_pedestrian_pairs: bool = True
    #: Vùng phân tích - đa giác toạ độ pixel [[x, y], ...]. Chỉ xét đối tượng có
    #: điểm neo (giữa cạnh đáy bbox) nằm trong vùng. Dùng để giới hạn phân tích
    #: trong phần mặt đường mà homography còn đúng: ở xa camera, vài pixel sai
    #: số bbox đã thành vài mét và xe ở làn kề trông như chồng lên nhau. Rỗng =
    #: cả khung hình. Áp dụng như nhau cho hệ thống và cảnh báo tham chiếu.
    analysis_region_px: list = field(default_factory=list)
    #: Thời gian (giây) theo dõi thêm sau lúc gần nhất để đọc động học sau đó -
    #: phân biệt va chạm thật (xe dừng) với chồng thân xe do sai số đo.
    contact_settle_s: float = 2.0
    #: Gom các khung hình của cùng một tình huống thành một sự kiện. Chỉ tắt
    #: khi chạy ablation để đo đóng góp của bước gom.
    episode_grouping: bool = True
    #: Ngưỡng góc (độ) phân loại kiểu xung đột.
    angle_rear_end: float = 30.0      # < 30°  ⇒ cùng hướng
    angle_crossing_min: float = 60.0  # 60-120° ⇒ cắt ngang
    angle_crossing_max: float = 120.0
    angle_head_on: float = 150.0      # > 150° ⇒ đối đầu


@dataclass
class RiskConfig:
    """Trọng số Risk Score và tham số Risk Map.

    Công thức (theo poster)::

        RS = 100 * σ( w1/TTC + w2/PET + w3*v_r + w4*Type + w5*Time )

    Trọng số mặc định dưới đây được **hiệu chỉnh trên tập synthetic có ground
    truth**: chọn sao cho phân bố Risk Score trải đều trong [0, 100] thay vì dồn
    cục ở một đầu. Bộ trọng số chưa hiệu chỉnh đẩy trung vị lên 98/100 - khi mọi
    cảnh báo đều "rất nguy hiểm" thì thang điểm không còn phân biệt được gì và
    người vận hành sẽ bỏ qua tất cả.

    Với tập hiện tại, phân bố thu được là p10 ≈ 21, trung vị ≈ 55, p90 ≈ 89.
    Chuyển sang hiện trường khác nên chạy lại :meth:`RiskScorer.calibrate` để
    giữ thang điểm có ý nghĩa.
    """

    w_ttc: float = 0.52
    w_pet: float = 0.32
    w_rel_speed: float = 0.072
    w_type: float = 0.38
    w_time: float = 0.14
    bias: float = -2.69               # dịch sigmoid để trung vị Risk Score ≈ 55
    #: Kích thước ô lưới Risk Map (mét).
    grid_size: float = 2.0
    #: Bán kính lan toả nhiệt của một sự kiện (mét).
    kernel_radius: float = 6.0
    #: Hằng số suy giảm theo thời gian (giây) cho risk map "24h gần đây".
    decay_tau: float = 900.0
    #: Số điểm nóng hiển thị trên dashboard.
    top_k_hotspots: int = 5


@dataclass
class BehaviorConfig:
    """Phân loại hành vi nguy hiểm (rule-based + ML classifier)."""

    enabled: bool = True
    model_path: str = "models/behavior_clf.joblib"
    #: Ngưỡng gia tốc phanh gấp (m/s²), giá trị âm.
    harsh_brake: float = -3.5
    #: Ngưỡng gia tốc tăng tốc đột ngột (m/s²).
    harsh_accel: float = 3.0
    #: Ngưỡng tốc độ đổi hướng (độ/giây) coi là tạt đầu.
    sharp_turn_rate: float = 45.0
    #: Cửa sổ tính đặc trưng (số frame).
    window: int = 15


@dataclass
class PrivacyConfig:
    """Ẩn danh dữ liệu - tuân thủ Điều 5 Thể lệ."""

    enabled: bool = False
    blur_faces: bool = True
    blur_plates: bool = True
    #: Cường độ làm mờ (kernel Gaussian, số lẻ).
    blur_kernel: int = 31
    #: Tỉ lệ phần trên bbox người được coi là vùng đầu/mặt.
    face_ratio: float = 0.22
    #: Dải dọc (tỉ lệ chiều cao bbox xe) chứa biển số. Camera đặt cao nhìn xiên: bbox
    #: gồm cả nóc xe nên biển số (cản trước/sau) nằm ở nửa dưới.
    plate_band: tuple[float, float] = (0.45, 0.98)

    # --- v2.2: che vừa khít + fail-safe theo tầng, xem privacy/anonymize.py --- #
    #: "failsafe" (mặc định) hoặc "legacy" (bản v2.0, chỉ để so sánh).
    mode: str = "failsafe"
    #: "pixelate" (khảm + mờ, không khôi phục được) | "gaussian" | "fill" (tô kín).
    method: str = "pixelate"
    #: Bề rộng vùng biển số, tỉ lệ bề rộng bbox xe (ô tô/xe tải; xe 2 bánh dùng 0.8).
    #: Rộng hơn bề ngang tấm biển vì nhìn chéo góc biển số lệch khỏi tâm bbox.
    plate_width: float = 0.75
    #: (v2.3, F4) Vùng đầu người trên xe 2 bánh: rộng ``rider_width`` bbox, từ trên
    #: mép tới ``rider_band`` chiều cao - đủ cho xe chở 2-3 người.
    rider_width: float = 0.90
    rider_band: float = 0.40
    #: (v2.3, F4) Vùng kính chắn gió của ô tô/xe tải đủ lớn trong khung.
    windshield: bool = True
    windshield_band: tuple[float, float] = (0.05, 0.50)
    windshield_width: float = 0.84
    windshield_min_px: float = 140.0
    #: Lề quanh vùng che: tỉ lệ cạnh vùng + số pixel cố định.
    pad: float = 0.08
    pad_px: int = 7
    #: Cạnh tối thiểu (px) của một vùng che - vật nhỏ ở xa vẫn có vùng che đủ phủ.
    min_region_px: int = 10
    #: Số frame tiếp tục che vùng biển số/mặt của đối tượng vừa mất dấu (0.5 s @30fps).
    hold_frames: int = 15
    #: Lề nới thêm mỗi frame mất dấu, pixel (bị chặn bởi hold_growth_cap × cạnh vùng).
    hold_growth_px: float = 2.0
    hold_growth_cap: float = 1.0
    #: Đối tượng gần như đứng yên (< static_speed_px px/frame) được giữ tới
    #: hold_static_frames frame (5 s) - lớp chuyển động không thấy vật đứng yên.
    hold_static_frames: int = 150
    static_speed_px: float = 1.0
    #: (v2.3) Vật mất dấu: ngoài vùng dự đoán, che cả chỗ thấy cuối (có thể nó đã
    #: dừng - đèn đỏ, kẹt xe) chừng nào còn dấu hiệu vật vẫn ở đó: trừ nền thấy tiền
    #: cảnh (>= stop_anchor_fg diện tích) hoặc ảnh vùng đó vẫn giống lúc thấy cuối.
    #: (v2.3, F5) Vật đứng yên mà tiền cảnh trong bbox < tỉ lệ này: nền đã "nuốt" nó,
    #: tiền cảnh bên trong là của vật khác => không trừ bbox đó khỏi lớp chuyển động.
    absorbed_fg: float = 0.15
    stop_anchor: bool = True
    stop_anchor_fg: float = 0.3
    #: Ảnh vùng neo còn tương quan >= ngưỡng này với lúc thấy cuối => vật vẫn đứng đó
    #: (kể cả khi trừ nền đã "nuốt" nó vào nền sau vài giây đứng yên).
    stop_anchor_ncc: float = 0.6
    stop_anchor_max_frames: int = 9000   # tối đa 5 phút @30fps
    #: Đối tượng mất dấu mà vị trí dự đoán nằm >= 50% trong bbox của một đối tượng
    #: khác đang được thấy (bị che khuất / bị NMS gộp, lớp chuyển động cũng không
    #: tách được) thì giữ tới hold_occluded_frames frame (3 s).
    hold_occluded_frames: int = 90
    #: Chống rung bbox: với vết đã ổn định (>= 3 lần thấy), nếu bbox frame này lệch
    #: khỏi vị trí dự đoán thì che HỢP của cả hai (bbox co/giật 1 frame không làm lộ).
    track_union: bool = True
    #: Lớp chuyển động (camera cố định): trừ nền MOG2 tìm vật đang chuyển động mà
    #: detector KHÔNG thấy => che vật đó. Thay cho việc che toàn khung khi detector hụt.
    motion: bool = True
    motion_width: int = 320          # độ phân giải xử lý trừ nền (px chiều ngang)
    motion_warmup: int = 25          # số frame học nền trước khi tin lớp này
    motion_history: int = 1500       # độ dài nhớ nền (frame): vật dừng lâu vẫn là tiền cảnh
    motion_min_area: float = 0.0004  # diện tích blob tối thiểu, tỉ lệ khung
    motion_max_fg: float = 0.45      # tiền cảnh vượt tỉ lệ này => cảnh đổi/rung, bỏ lớp này
    #: (v2.3) Cân bằng độ sáng trước khi trừ nền: cảnh tối đột ngột (mây, mất đèn,
    #: hầm) được nhân hệ số về mức sáng tham chiếu, để lớp chuyển động vẫn thấy người
    #: đi bộ mà detector bỏ sót. Thiếu bước này, seed 101 lộ 3 vùng mặt trong cảnh tối.
    motion_normalize: bool = True
    #: (v2.3) Nới vùng che quanh vật chuyển động bị bỏ sót: khối MOG2 thường chỉ
    #: phủ phần chuyển động rõ nhất của xe/người, biển số ở mép khối bị hở một nửa.
    motion_pad: float = 0.20
    motion_pad_px: float = 4.0
    #: (v2.3) Trong lúc lớp chuyển động còn học nền (motion_warmup frame đầu video)
    #: chưa có gì đỡ khi detector hụt => che toàn khung (≈0,8 s đầu mỗi video).
    warmup_fallback: bool = True
    motion_max_gain: float = 10.0    # hệ số nhân sáng tối đa
    motion_ref_alpha: float = 0.002  # tốc độ mức sáng tham chiếu đi theo cảnh (~17 s @30fps)
    #: Vùng luôn che bất kể detector (đa giác pixel [[x, y], ...]) - vỉa hè, cửa nhà...
    zones: list = field(default_factory=list)
    #: Che dải trên cùng khung hình (tỉ lệ chiều cao, 0 = tắt). Không khuyến nghị
    #: từ v2.2 - lớp chuyển động đã bắt vật nhỏ ở xa mà không che cả dải.
    far_field_y: float = 0.0
    #: Che dải sát mép trái/phải (0 = tắt). Không khuyến nghị từ v2.2 (như trên).
    edge_band: float = 0.0
    #: Che toàn khung CHỈ khi không còn lớp nào dùng được (detector lỗi và lớp chuyển
    #: động chưa sẵn sàng/cảnh đổi đột ngột): "frame" | "drop" (bỏ frame) | "none".
    fallback: str = "frame"
    #: Che toàn khung ngắn hạn khi độ sáng toàn cảnh đổi đột ngột (>25%): lúc đó cả
    #: lớp chuyển động lẫn detector đều kém tin cậy. Chỉ vài frame mỗi lần đổi sáng.
    light_change_fallback: bool = True
    #: Giữ ngần này frame che toàn khung sau sự cố trên (để lớp chuyển động học lại).
    fallback_hold: int = 3
    #: (v2.1) độ sáng dưới ngưỡng => che toàn khung. v2.2 mặc định TẮT (0): cảnh
    #: tối vẫn được lớp chuyển động + bám vết bảo vệ, che toàn khung chỉ làm mất video.
    min_brightness: float = 0.0
    #: (v2.1) số detection sụt dưới tỉ lệ này so với trung bình => che toàn khung.
    #: v2.2 chỉ ghi nhận sự kiện, xử lý bằng bám vết + lớp chuyển động.
    dropout_ratio: float = 0.35
    dropout_min_prev: float = 3.0
    dropout_window: int = 15
    #: (v2.1, chỉ còn cho bản tham chiếu) bbox thấp hơn => che cả bbox.
    small_box_px: int = 64
    #: (v2.1, chỉ còn cho bản tham chiếu) lề tăng theo tỉ lệ mỗi frame mất dấu.
    hold_growth: float = 0.03
    #: Bộ dò thứ hai độc lập (OpenCV Haar mặt + biển số): "none" | "haar".
    secondary: str = "none"
    #: Cho phép xuất video KHÔNG ẩn danh. Chỉ có hiệu lực khi detector là
    #: ReplayDetector (dữ liệu mô phỏng); với detector thật luôn bị ép ẩn danh.
    allow_unblurred_output: bool = False


@dataclass
class VideoConfig:
    """Nguồn video và tuỳ chọn xuất."""

    source: str = "data/samples/synthetic_intersection.mp4"
    start_frame: int = 0
    max_frames: int = 0               # 0 = xử lý hết
    stride: int = 1                   # bỏ bớt frame để tăng tốc
    resize_width: int = 0             # 0 = giữ nguyên
    fps_override: float = 0.0         # dùng khi metadata video sai
    write_overlay: bool = True
    overlay_path: str = "data/outputs/overlay.mp4"


@dataclass
class SiteConfig:
    """Mô tả hiện trường - hiển thị trên dashboard và báo cáo."""

    name: str = "Ngã tư Hàng Xanh, Q. Bình Thạnh, TP.HCM"
    short_name: str = "Hàng Xanh"
    camera_height_m: float = 12.0
    approaches: list[str] = field(
        default_factory=lambda: ["Hướng 1", "Hướng 2", "Hướng 3", "Hướng 4"]
    )
    lanes: int = 3


@dataclass
class Config:
    """Cấu hình gốc, gom toàn bộ các khối con."""

    site: SiteConfig = field(default_factory=SiteConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    homography: HomographyConfig = field(default_factory=HomographyConfig)
    conflict: ConflictConfig = field(default_factory=ConflictConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    behavior: BehaviorConfig = field(default_factory=BehaviorConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    db_path: str = "data/outputs/saferoad.db"
    output_dir: str = "data/outputs"

    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: Any) -> "Config":
        """Nạp cấu hình từ file YAML; khoá thiếu sẽ lấy giá trị mặc định."""
        cfg = cls()
        if path is not None:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            cfg = cls.from_dict(raw)
        if overrides:
            cfg = cls.from_dict({**cfg.to_dict(), **overrides})
        return cfg

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        sections = {
            "site": SiteConfig,
            "video": VideoConfig,
            "detection": DetectionConfig,
            "tracking": TrackingConfig,
            "homography": HomographyConfig,
            "conflict": ConflictConfig,
            "risk": RiskConfig,
            "behavior": BehaviorConfig,
            "privacy": PrivacyConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, klass in sections.items():
            data = raw.get(key) or {}
            valid = {f for f in klass.__dataclass_fields__}
            unknown = set(data) - valid
            if unknown:
                raise ValueError(
                    f"Cấu hình '{key}' có khoá không hợp lệ: {sorted(unknown)}. "
                    f"Khoá hợp lệ: {sorted(valid)}"
                )
            kwargs[key] = klass(**data)
        for scalar in ("db_path", "output_dir"):
            if scalar in raw:
                kwargs[scalar] = raw[scalar]
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
