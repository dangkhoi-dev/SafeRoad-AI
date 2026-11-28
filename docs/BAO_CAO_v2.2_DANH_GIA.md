# SafeRoad AI v2.2 - Báo cáo rà soát độ tin cậy đánh giá (mục 1-5, 7, 8 của góp ý)

Ngày: 28/11/2026. Bản làm việc = v2.0 (bản nộp) + bản vá quyền riêng tư v2.1 + các thay đổi
dưới đây. Mục 6 (lộ mặt/biển số, vùng che quá lớn) do một luồng việc riêng xử lý, bản này không
sửa mã che mờ (`privacy/anonymize.py`, `privacy/verify.py`).

Quy ước trong báo cáo: **[TÁI HIỆN]** = chạy lại được trong môi trường kiểm chứng;
**[ĐỌC FILE]** = chỉ đọc từ file kết quả lưu sẵn, không chạy lại được; **[BỊ CHẶN]** = thiếu
dữ liệu/trọng số; **[GIẢ ĐỊNH]** = suy luận chưa có dữ liệu kiểm chứng.

Môi trường kiểm chứng: Linux x86_64, Intel Xeon 2,30 GHz 4 luồng, 15 GB RAM, không GPU,
Python 3.12.3, numpy 2.5.5, opencv-python 5.1.0.95, torch 2.15.0, ultralytics 8.4.220,
scikit-learn 1.9.1 (đầy đủ trong `requirements-lock.txt`).

---

## 1. Chốt phiên bản và bảng đối chiếu

### 1.1 Tài liệu còn thiếu

* **Đề thi / rubric chính thức của Bảng C: không có trong bản tải lên.** Bảng dưới đối chiếu
  theo 3 yêu cầu của hội đồng mà README và báo cáo cải tiến dẫn lại, không theo rubric gốc.
* **`.github/workflows/` không có trong bản tải lên** nên không đối chiếu được CI gốc. Đã thêm
  `.github/workflows/ci.yml` (đề xuất): cài theo `requirements-lock.txt`, chạy test, kiểm tra
  mọi JSON trong `data/outputs` đọc được bằng parser nghiêm ngặt, kiểm tra README khớp file kết quả.
* Thiếu để chạy lại phần video thật: `data/raw/`, `data/processed/` (video + bundle nhãn .pkl),
  `models/yolo11n.pt`, `data/samples/demo_sample.mp4`. Có: `models/saferoad_street_yolo11n.pt`,
  `models/saferoad_mvti_yolo11n.pt`, `models/behavior_clf.joblib`.
* Mọi kết quả đã lưu ghi `git_commit = 5249dcc-dirty` (riêng archive_before_lane_gate:
  `476ab01`). Bản tải lên không có thư mục `.git`, nên **không xác định được chính xác mã đã
  sinh ra các số hiện tại**. Từ v2.2, mỗi file kết quả ghi thêm `source_tree_sha256` (băm
  toàn bộ `src/saferoad`) và phiên bản torch/ultralytics/scipy.

### 1.2 Bảng yêu cầu - chức năng - bằng chứng

| Yêu cầu (theo README/báo cáo) | Chức năng đáp ứng | File / kết quả chứng minh | Phần còn thiếu |
|---|---|---|---|
| Độ chính xác phát hiện xe (mAP thấp) | Tinh chỉnh YOLO11n theo camera, chia theo thời gian | `evaluation_street_*_test.json`, `evaluation_mvti_*_test.json` [ĐỌC FILE] | Chưa có camera thứ hai; đại lộ chưa đo trên xe "chưa thấy" |
| Tracking (IDF1 thấp) | ByteTrack + kẹp xe đứng yên | cùng các file trên [ĐỌC FILE] | IDF1 thật vẫn 0,22-0,26 |
| Cảnh báo đúng / báo nhầm trên video thật | Cổng khoảng cách, cổng cùng làn, nhãn người + kappa | `review_score_*.json`, `lane_gate_check.json` [ĐỌC FILE] | Chưa có sự kiện thật độc lập ⇒ recall video thật chưa đo được |
| Kết quả tái hiện được | evaluate có đối soát + reproducibility | `evaluation.json` [TÁI HIỆN, mục 1.4] | Phần video thật [BỊ CHẶN] |
| Demo chạy thật | Tab "Chạy thử video", job một luồng | `dashboard/jobs.py`, test mới [TÁI HIỆN] | FPS đầu-cuối thấp hơn số README (mục 7) |
| Quyền riêng tư | v2.1 (luồng việc khác) | `docs/privacy/*` | xem luồng mục 6 |

### 1.3 Hai con số 11 và 2 cảnh báo thuộc hai cấu hình khác nhau

| File | Cảnh báo | Cấu hình | Lệnh |
|---|---:|---|---|
| `archive_before_lane_gate/street_heldout_results.json` (= tập mà `review_score_street_heldout.json` chấm) | 11 | trước cổng cùng làn (commit 476ab01) | `saferoad run --config configs/street.yaml --source street_heldout_300_741s.mp4 ...` |
| `street_heldout/results.json`, `lane_gate_check.json` (`alerts_after`) | 2 | có cổng cùng làn, `lateral_half_width_m = 1,75` | cùng lệnh, mã hiện tại |

`review_score_street_heldout.json` chấm 11 cảnh báo của bản **trước** cổng; 2 cảnh báo còn lại
của bản hiện tại nằm trong 11 cảnh báo đó nên đã có nhãn (cả hai "normal").

### 1.4 Tái hiện luồng mô phỏng [TÁI HIỆN]

Lệnh người dùng thực sự chạy (HUONG_DAN mục 2): `saferoad simulate --duration 300 --seed 42`
rồi `saferoad evaluate`.

| | Precision | Recall | F1 | IDF1 | Bundle sha256 |
|---|---|---|---|---|---|
| Đã lưu (`evaluation.json`) | 0,5326 (49/92) | 0,7656 (49/64) | 0,6282 | 0,9828 | 19bbe7ca9321ba2c |
| Chạy lại, mã v2.1 | 0,5326 (49/92) | 0,7656 (49/64) | 0,6282 | 0,9828 | 19bbe7ca9321ba2c |
| Chạy lại, mã v2.2 | 0,5326 (49/92) | 0,7656 (49/64) | 0,6282 | (xem `evaluation_v22.json`) | 19bbe7ca9321ba2c |

`config_sha256` khác (2811… → d764…) vì v2.1 thêm khoá cấu hình quyền riêng tư; tham số xung
đột không đổi. Simulate mất 68 s, evaluate 24 phút trên máy kiểm chứng.

### 1.5 Truy nguyên một con số trong báo cáo (ví dụ)

"Báo nhầm 89,7/giờ trên 441 s chưa từng dùng" →
`data/outputs/review_score_street_heldout.json` (`false_alarms_per_hour`) → tính bằng
`scoring.per_hour(fp = 11, duration_s = 441,54)` = 11 / (441,54 / 3600) → 11 FP lấy từ nhãn đồng
thuận của 2 người (`labels_street_heldout_hung.csv`, `labels_street_heldout_khoi.csv`) trên
`review_candidates_street_heldout.csv` → danh sách sinh từ lệnh `saferoad run --config
configs/street.yaml --source data/processed/street/street_heldout_300_741s.mp4 --review-csv ...`
với cấu hình trước cổng cùng làn → đoạn video 300-741 s của video Kaggle. Các con số khác truy
theo cùng chuỗi: `reproducibility.command`, `config`, `config_sha256`, `source_tree_sha256`.

---

## 2. Bộ chấm điểm - trường hợp biên [TÁI HIỆN, đã sửa]

Tái hiện trên mã v2.1 (`repro_scoring_old.out` trong gói bàn giao):

| Vị trí | Lỗi tái hiện được | Sửa | Test |
|---|---|---|---|
| `scoring.summary_metrics` | TP=FP=FN=0 ⇒ F1 = 0,0 (cũng thấy trong file đã lưu `evaluation_street_*_test.json`, `alerts.metrics_vs_reference.f1 = 0.0` với P, R đều 0/0) | `f1_score()` = 2TP/(2TP+FP+FN), mẫu 0 ⇒ `null`; kèm `f1_counts`. README/PDF/dashboard in "không xác định" | `TestF1` (4 test) |
| `scoring.reconciliation` | thời lượng 0 ⇒ `hours = NaN` (JSON nghiêm ngặt từ chối); thời lượng -3600 s ⇒ báo nhầm/giờ = -2,0 | `validate_duration()`: âm/NaN/inf/không phải số ⇒ `ValueError`; 0 ⇒ mọi tỉ lệ /giờ `null` | `TestReconciliationDuration` (7) |
| `scoring.ttc_bands` | nhãn chỉ thoả PET có TTC = +inf (giá trị `NO_COLLISION` mà simulator dùng) không thuộc dải nào: trong `evaluation.json` tổng mẫu số các dải = **44 / 54** nhãn near-miss | dải cuối là [3,0; +inf]; TTC thiếu/NaN/âm vào dòng riêng có lý do; tổng mẫu số luôn = số nhãn near-miss | `TestTtcBands` (3) |
| `real_conflicts.score_reviewed` | 11/11 cùng nhãn normal ⇒ kappa `null` nhưng `kappa_ok = true` | `kappa_status` = pass / fail / undefined / not_computed; `kappa_ok = null` khi không xác định; `agreement_text` = "đồng thuận thô 11/11, kappa không xác định" | `TestKappaTriState` |
| bỏ sót ngoài danh sách | `saferoad review-score --extra-missed` mặc định 0 và API mặc định 0 ⇒ "chưa ai xem" thành "0 bỏ sót, 0 bỏ sót/giờ" | mặc định `None`; `miss_review.status` = not_reviewed / reviewed_none_found / reviewed_found; recall toàn video chỉ tính khi đã rà; thêm `recall_within_candidates` | `TestMissReviewStates` |

Nơi đọc cờ cũ đã cập nhật: `cli.cmd_review_score`, `scripts/score_reviews.py`,
`scripts/build_readme_tables.py`, `scripts/build_improvement_report.js`, `scripts/build_report.js`,
`evaluation/grid.py` (trước đây `f"{f1:.3f}"` sẽ lỗi với `null`), `dashboard/static/index.html`.
Đã chạy lại `score_reviews.py`, `build_readme_tables.py` và `build_improvement_report.js` (docx +
PDF qua LibreOffice): bảng 1d giờ hiện "không xác định (đồng thuận thô 11/11)", "chưa rà toàn
video", "chưa đo được (0 sự kiện thật)". Hai test cũ mã hoá hành vi sai (`kappa_ok is True`,
recall khi chưa rà) đã sửa theo hợp đồng mới.

**Cần đội xác nhận:** file cũ ghi `extra_missed = 0` cho đoạn 441 s. Vì CLI cũ mặc định 0, số này
không chứng minh được là hai người đã xem hết video. Bản v2.2 giữ trạng thái "đã rà, 0 ca" theo
đúng nội dung README cũ; nếu Hùng/Khôi **chưa** xem hết 441 s, chạy lại
`python scripts/score_reviews.py` (không `--missed`) để về trạng thái "chưa rà toàn video".

---

## 3. Đánh giá lại cổng cùng làn trên dữ liệu độc lập

**Trạng thái: chờ dữ liệu. Recall trên camera độc lập chưa đo được.** Không có video từ camera
khác, cũng không có đoạn mới của camera đại lộ đã được gán nhãn mù.

Đã chuẩn bị:
* `docs/protocol_danh_gia_doc_lap_v1.md`: khoá cấu hình, mức độ độc lập, quy trình hai người
  gán nhãn xem hết video trước khi thấy cảnh báo, ghép, báo cáo theo camera, tách clip chọn lọc.
* `scripts/independent_eval.py lock|score`, `src/saferoad/evaluation/blind_labels.py`: ghép
  một-một theo thời gian (2 s) + vị trí (150 px) + loại xe; cảnh báo thứ hai trên cùng sự kiện là
  FP có cờ `duplicate_of`; báo cáo bật/tắt cổng (`false_alarms_removed`,
  `true_events_lost_by_gate`); clip thiếu nhãn ⇒ `cho_nhan`, không ghi 0.
* `saferoad run --no-lane-gate --no-db --trace-events 3` để chạy bật/tắt trên cùng đầu vào.
* Mẫu: `docs/templates/nhan_su_kien_mu.csv`, `docs/templates/manifest_danh_gia_doc_lap.yaml`.
* 7 test (`tests/test_blind_eval.py`).

Kết quả cũ 11 → 2 trên 441 s giữ nguyên làm bằng chứng phân tích lỗi (`independent: false`).

---

## 4. Cổng cùng làn và ca xe máy tạt đầu

### 4.1 Cách hệ thống mở, gộp, chốt một sự kiện (đọc mã `conflict/detector.py`)

* Episode **mở** ở khung đầu tiên cặp xe qua mọi cổng và TTC < 3 s hoặc PET ngoại suy < 1,5 s.
  Từ lúc này overlay tô cảnh báo tạm (`active_alerts`); không ghi CSDL.
* Episode **kết thúc** khi cặp không thoả điều kiện quá 5 khung, rồi **chờ đo PET** tới 4 s và
  thêm 2 s sau lúc gần nhất để phân loại va chạm; lúc đó mới qua cổng khoảng cách (3 m), cổng độ
  dài (≥ 3 khung) và được **chốt** (ghi results.json/CSDL).
* Sự kiện cùng cặp trong 8 s được **gộp** vào sự kiện trước. Lưu ý: sự kiện trước đã ghi CSDL;
  khi gộp, bản trong bộ nhớ/results.json được cập nhật nhưng **CSDL không được cập nhật** (không
  có lệnh UPDATE) - dashboard đọc CSDL có thể lệch results.json. Chưa sửa, ghi vào phần còn thiếu.
* v2.2 thêm `t_open` (mở episode) và `t_emit` (chốt) vào mỗi sự kiện. Trên mô phỏng 300 s
  (133 sự kiện, mã v2.2): **chốt sau đỉnh nguy hiểm trung vị 2,9 s (p90 4,4 s, tối đa 7,0 s)**;
  overlay mở trước đỉnh trung vị 0,43 s. Vì vậy **không được gọi sự kiện ghi trong kết quả là
  "cảnh báo sớm"**; chỉ overlay tạm thời có thể sớm, và độ sớm đó phải đo qua luồng chạy thật.

### 4.2 Bảng trước/sau theo tình huống [TÁI HIỆN trên quỹ đạo tổng hợp]

`scripts/lane_gate_scenarios.py`: quỹ đạo thật sinh bằng động học (m, s), cộng nhiễu vị trí có
tương quan thời gian (τ = 0,3 s), đi qua đúng TrajectoryProcessor → ConflictDetector với cấu hình
`configs/street.yaml`. 40 seed kiểm tra (100-139), không dùng khi chọn tham số. "Tỉ lệ cảnh báo"
= số seed có cảnh báo / 40. "Mở" = `t_open` trừ lúc TTC thật < 3 s lần đầu (âm = sớm hơn, thường
do nhiễu). Kết quả đầy đủ: `data/outputs/lane_gate_scenarios.json`.

| Tình huống | Không cổng | Cổng v2.0/2.1 | Cổng + ngoại lệ nhập làn (tắt mặc định) |
|---|---|---|---|
| S1 song song, lệch 2,4 m, σ 0,15 m (đáp án: không có xung đột) | 0,85 báo nhầm | **0,00** | 0,07 |
| S1 song song, lệch 2,4 m, σ 0,35 m | 1,00 | 0,60 | 0,80 |
| S1 song song, lệch 3,5 m, σ 0,35 m | 0,85 | 0,15 | 0,38 |
| S2 xe máy nhập làn 1,5 s (nhanh), không nhiễu | 1 / mở +0,22 s | 1 / **mở +0,68 s** | 1 / +0,62 s |
| S2 nhập làn 2,5 s, lệch đầu 2,5 m, không nhiễu | 1 / +0,23 s | **0 (mất)** | 1 / +0,73 s |
| S2 nhập làn 4,0 s, lệch đầu 2,5 m, không nhiễu | 1 / +0,23 s | **0 (mất)** | 0 |
| S2 nhập làn 2,5 s, lệch đầu 3,5 m, không nhiễu | 1 / +0,23 s | **0 (mất)** | 1 / +0,43 s |
| S2 nhập làn 2,5 s, lệch 2,5 m, σ 0,15 | 1,00 | 0,85 | 0,97 |
| S2 nhập làn 4,0 s, lệch 2,5 m, σ 0,15 | 1,00 | 0,40 | 0,80 |
| S2 nhập làn 2,5 s, lệch 3,5 m, σ 0,15 | 1,00 | 0,45 | 1,00 |
| S2 nhập làn 4,0 s, lệch 3,5 m, σ 0,15 | 0,93 | 0,45 | 0,85 |
| S3 cùng làn, xe trước phanh, thẳng hàng, σ 0,35 | 1,00 / +0,25 s | 1,00 / +0,28 s | 1,00 |
| S3 cùng làn, xe máy lệch mép 1,3 m, σ 0,35 | 1,00 | 1,00 | 1,00 |
| S4 xe máy rẽ gấp (0,8 s) | 1,00 / −0,35 s | 1,00 / +0,32 s | 1,00 / +0,25 s |
| S4 + mất dấu 0,4 s | 1,00 / −0,35 s | 1,00 / +0,68 s | 1,00 / +0,65 s |
| S4 + đổi ID giữa lúc rẽ | 1,00 / +0,42 s | 1,00 / +0,42 s | 1,00 / +0,42 s |

Kết luận:

1. **Lỗi tái hiện được: cổng cùng làn làm mất ca xe máy nhập làn chậm.** Không nhiễu, bản không
   cổng bắt 5/6 ca nhập làn; cổng v2.0/2.1 chỉ giữ 2 ca nhanh (1,5 s) và mở cảnh báo muộn hơn
   0,46-0,60 s. Ca nhập làn 2,5-4 s bị mất vì khi lệch ngang xuống dưới 1,75 m thì ô tô đã phanh,
   tốc độ tiếp cận dưới 3 m/s, episode không mở hoặc quá ngắn. Có nhiễu, cổng giữ 40-85 %.
2. Cổng **đạt mục tiêu thiết kế** ở ca song song (0,85 → 0,00 báo nhầm khi nhiễu 0,15 m) và **không
   làm mất** ca bám đuôi cùng làn kể cả xe máy lệch mép làn 1,3 m.
3. Rẽ gấp: cổng không áp dụng (> 45°/s) nên không mất ca, nhưng mở muộn hơn ~0,7 s so với không
   cổng ở khung đầu của cú rẽ (lúc tốc độ đổi hướng còn dưới 45°/s). **Đổi ID** làm mở cảnh báo
   sau điểm gần nhất ở 100 % seed với mọi biến thể ⇒ lỗi thuộc **tracking**, không thuộc cổng.
   Mất dấu 0,4 s không làm mất ca nhưng với cổng, cảnh báo mở trước điểm gần nhất chỉ còn 1/40 seed.
4. **Đã thử sửa** bằng ngoại lệ nhập làn (`conflict.lane_gate_cutin_s`): chọn tham số chỉ trên
   seed phát triển 0-29 (`lane_gate_cutin_tuning_dev_*.json`). Dùng vận tốc tức thời: báo nhầm
   song song tăng 0,16 → 0,59-0,67, loại. Dùng xu hướng lệch ngang giảm liên tục 0,6 s: báo nhầm
   0,16 → 0,30, ca nhập làn 0,67 → 0,90. Trên seed kiểm tra: lấy lại gần hết ca nhập làn nhưng báo
   nhầm song song nhiễu lớn tăng (0,60 → 0,80; 0,15 → 0,38). **Vì đánh đổi này chưa được kiểm
   trên video thật, ngoại lệ được cài nhưng TẮT mặc định** (hành vi v2.1 giữ nguyên, kiểm chứng:
   evaluate mô phỏng cho đúng P/R cũ). Đề xuất bật khi đánh giá mù trên camera có nhiều xe máy
   cho thấy lợi ích; muốn bật: `lane_gate_cutin_s: 1.0`, `lane_gate_cutin_min_speed: 1.0`,
   `lane_gate_cutin_mode: trend` trong mục `conflict` của cấu hình.

### 4.3 Biên ngưỡng, đơn vị, FPS

* Test khoá biên (`tests/test_lane_gate.py`, 16 test mới): lệch ngang 1,7499 m không chặn,
  1,75 / 1,7501 m chặn; góc 29,9° chặn, đúng bằng ngưỡng và 30,1° không chặn (điều kiện ngặt
  "< 30°"); tốc độ rẽ 44,9 / 45,0°/s vẫn xét cổng, 45,1°/s (cả chiều âm) bỏ qua cổng.
* Cùng quỹ đạo vật lý, đổi FPS (S5): quyết định cổng tại một thời điểm không phụ thuộc FPS,
  nhưng **pipeline phụ thuộc FPS**: bám đuôi mở cảnh báo sau TTC<3 s thật +0,27 s ở 30 FPS,
  +0,30 s ở 25, +0,43 s ở 15, +0,70 s ở 10 FPS. Nguyên nhân: nhiều tham số tính theo **khung**
  chứ không theo giây (cửa sổ làm mượt 5 khung, EMA vận tốc mỗi khung, cửa sổ tốc độ rẽ 15 khung,
  ân hạn 5 khung, độ dài tối thiểu 3 khung). Chưa đổi (ảnh hưởng mọi kết quả, cần kiểm lại toàn
  bộ); đề xuất chuyển sang đơn vị giây.

### 4.4 Gần / xa camera và sai số hiệu chuẩn [GIẢ ĐỊNH về mô hình nhiễu]

Nhiễu vị trí giả định tăng theo bình phương khoảng cách (0,10 m ở 5 m → 0,78 m ở 60 m), bậc độ
lớn khớp sai số leave-one-out 0,74 m của hiệu chuẩn đại lộ:

| Khoảng cách | σ | Bám đuôi cùng làn (lệch 1 m) giữ được | Song song lệch 2,4 m bị loại |
|---|---|---|---|
| 5 m | 0,10 | 100 % | 100 % (0,55 → 0,00) |
| 25 m | 0,22 | 100 % | 84 % (0,93 → 0,15) |
| 45 m | 0,48 | 100 % | 12 % (1,00 → 0,88) |
| 60 m | 0,78 | 100 % | 0 % (0,97 → 0,97) |

Sai số tỉ lệ ngang ±7 % (bề rộng làn thật 3,25-3,75 m so với giả định 3,5 m): cổng vẫn loại
97-100 % ca song song, vẫn giữ ca bám đuôi. ⇒ **Phạm vi cổng còn tác dụng: khoảng ≤ 25-30 m
tính từ chân camera** với chất lượng định vị hiện tại; xa hơn cổng không còn loại được báo nhầm
(nhưng cũng không làm mất ca cùng làn). Lưu ý điểm hiệu chuẩn đại lộ chỉ có ở x = 0 và x = −3,5 m,
y từ −5,2 đến 51 m; vùng phân tích kéo tới 65 m là ngoại suy.

---

## 5. Tách lỗi nhận diện / theo vết / suy luận

### 5.1 Chia tập (`scripts/split_overlap_audit.py`, `data/outputs/split_overlap_audit.json`)

| Bộ | Train | Khoảng trống | Test | Val | Ảnh train liền kề | ID xe chung train-test |
|---|---|---|---|---|---|---|
| Đại lộ | khung 0-6299, mỗi 10 khung (630 ảnh) | 10 s | 6600-8999 (220-300 s) | lấy trong đoạn test (80 ảnh) | 0,33 s | **chưa tính** (thiếu `street_groundtruth.pkl`) |
| MVTI | 0-1499, mỗi 5 khung (300 ảnh) | 6,7 s | 1700-2440 (57-81 s) | lấy trong đoạn test (50 ảnh) | 0,17 s | 14/17 xe test đã xuất hiện trước khung 1500 [ĐỌC FILE] |

* Hai bộ đều là **một video, một camera**, chia theo thời gian, không trùng khung.
* Ảnh val nằm trong đoạn test. Trọng số dùng là `last.pt` (kiểm tra `train_street_yolo.py`: copy
  `weights/last.pt`) nên không chọn epoch theo val, nhưng số epoch (10 / 15) được chọn thế nào
  thì không có ghi chép.
* Ảnh train cách nhau 0,17-0,33 s gần như trùng nhau: cỡ mẫu hiệu dụng nhỏ hơn nhiều số ảnh.
* MVTI giữ nguyên kết quả trên **3 xe mới, 500 hộp, chỉ lớp car**: mAP@0,5 0,322 → 0,574.
  Định nghĩa "đã thấy" = xuất hiện trước khung 1500 (không phải "có trong ảnh train").
* **Đại lộ chưa có phép đo trên xe chưa thấy**: mAP 0,052 → 0,202 có thể gồm xe đỗ/xe chờ có
  mặt ở cả train và test. Cần chạy `evaluate-real --seen-before 6300` cho đại lộ.

### 5.2 Hai cảnh báo sai còn lại trên đoạn đại lộ 441 s [ĐỌC FILE `street_heldout/results.json`]

| | CF00001 | CF00002 |
|---|---|---|
| Thời điểm (giây trong đoạn 300-741 s) | 342,10 (khung 10263) | 347,47 (khung 10424) |
| Loại xe | ô tô - ô tô (track 867, 872) | ô tô - ô tô (track 854, 860) |
| Kiểu / góc tiếp cận | lane_change / 31,0° | turning / 34,0° |
| TTC / PET | 0,17 s / PET ngoại suy 0,0, PET đo không có (`no_zone`) | không có / PET đo 0,62 s |
| Tốc độ tiếp cận, khoảng cách | 10,75 m/s, 0,98 m | 12,33 m/s, 1,55 m |
| Lệch ngang tại đỉnh | 2,94 m | 2,65 m |
| Vị trí mặt đất / pixel | (−1,57; 53,98) m / (771; 678) px | (−1,38; 0,09) m / (1157; 1040) px |
| Lý do cảnh báo | TTC 0,17 s, tốc độ tiếp cận cao, khoảng cách 1,0 m | PET 0,62 s, tốc độ tiếp cận cao |
| Nhãn người | normal (2/2) | normal (2/2) |

Giả thuyết [GIẢ ĐỊNH, cần track gốc để xác nhận]: cả hai nằm ở **mép vùng phân tích**.
CF00001 ở y = 54 m, xa hơn điểm hiệu chuẩn xa nhất (51 m) - homography ngoại suy, mỗi pixel là
hàng mét. CF00002 ở pixel y = 1040/1080 - sát mép dưới khung hình, bbox có thể bị cắt làm điểm
neo nhảy. Cả hai có góc tiếp cận vừa vượt 30° nên cổng không áp dụng; hai ô tô đi cùng chiều trên
đại lộ thẳng mà lệch hướng 31-34° là bất thường, nhiều khả năng do nhiễu hướng. **Trường dữ liệu
còn thiếu**: quỹ đạo hai track (bbox, điểm neo, vận tốc theo khung), khung hình video tại hai
thời điểm, độ tin cậy detector. v2.2 thêm `--trace-events` để lần sau results.json mang sẵn các
trường này. Không chỉnh ngưỡng theo hai ca này (đoạn 441 s không còn độc lập).

### 5.3 Quy trình phân tích một FN (áp dụng khi có sự kiện thật)

Theo thứ tự, mỗi câu trả lời lấy từ `trace` của sự kiện và funnel: (1) hai xe có hộp YOLO
đúng lúc không (score, bbox trong `trace`); (2) ID có giữ được không (track id đổi ⇒ lỗi tracking,
như S4); (3) toạ độ mặt đất có hợp lý (nhảy > 1 m/khung, ngoài vùng hiệu chuẩn); (4) quy tắc nào
loại cặp (`event_funnel`: proximity / too_short / pet_measured; `gate_log` cho cổng cùng làn);
(5) có bị gộp (`merged_into_previous`) hay bộ chấm ghép sai (`duplicate_of`). So detector gốc với
tinh chỉnh trên cùng tập độc lập bằng `evaluate-real` (bảng detection + tracking + cảnh báo đã
có sẵn) khi có video và bundle nhãn.

---

## 7. Tốc độ và độ ổn định

### 7.1 Con số 14,9 FPS nghĩa là gì [ĐỌC FILE]

`processing_fps` = 1000 / trung vị độ trễ phần xử lý một khung, **không gồm đọc/giải mã video**.
Tốc độ đầu-cuối = số khung / thời gian chạy:

| Lần chạy (đã lưu) | Khung | processing_fps | Thời gian | Đầu-cuối |
|---|---:|---:|---:|---:|
| Đại lộ 441 s, hiện tại (`street_heldout/results.json`) | 13 246 | 14,93 | 1 342 s | **9,87 FPS** |
| Đại lộ 441 s, trước cổng | 13 246 | 13,96 | 2 408 s | 5,50 FPS |
| Đại lộ test 80 s, tinh chỉnh | 2 409 | 13,67 | 277 s | 8,70 FPS |
| MVTI test 25 s, tinh chỉnh | 741 | 15,20 | 49,5 s | 14,97 FPS |

Máy, CPU, độ phân giải đầu vào của các lần chạy này không được ghi. Video đại lộ 1920×1080,
30 FPS, YOLO11n imgsz 640, CPU. Thời gian từng bước (đại lộ 441 s): detect 60,5 ms, track 2,7,
quỹ đạo 2,3, xung đột 0,3 ms/khung.

### 7.2 Đo lại trên máy kiểm chứng

Xem mục 7.4 (bảng do `scripts/benchmark_pipeline.py` sinh, `data/outputs/benchmark.json`).
Từ v2.2, mỗi results.json có thêm `wall_fps` và `decode_ms_median`.

### 7.3 Độ bền - lỗi tái hiện được và đã sửa [TÁI HIỆN]

Tái hiện trên mã v2.1 (`repro_robust_old.out`):

| Đầu vào | v2.1 | v2.2 | Test |
|---|---|---|---|
| Video không đọc được khung nào (start_frame vượt độ dài, video rỗng nội dung) | "thành công", 0 sự kiện, `processing_fps = 1 000 000 000` | `RuntimeError` "Không đọc được khung hình nào…" | `test_zero_frames_read_is_an_error_not_infinite_fps` |
| File hỏng / rỗng | lỗi rõ (đã đúng) | giữ nguyên | `test_corrupt_video…`, `test_empty_file…` |
| Thiếu trọng số | lỗi rõ + lệnh tải (đã đúng) | giữ nguyên | `test_missing_weights_message` |
| Hiệu chuẩn đại lộ trên video 320×240 | chạy bình thường với homography sai | `ValueError` nếu `homography.frame_size` (đã khai báo 1920×1080 trong `street.yaml`) khác video; job dashboard tự về chế độ xấp xỉ (kiểm cả chiều cao) | `test_calibration_*` |
| Dừng giữa chừng khi đang ghi overlay | **file overlay dở dang được ghi dấu `.privacy.json` "đã ẩn danh hoàn tất"**, phiên CSDL trông như đã xong | xoá overlay dở, không ghi dấu; phiên CSDL `status = failed` (cột mới, tự thêm vào CSDL cũ); job lỗi xoá mọi file kết quả dở | `test_interrupted_run…`, `test_old_database_gets_status_column`, `test_job_with_corrupt_upload…` |
| FPS video = 0/NaN | dùng nguyên | `ValueError` đề nghị `fps_override` | - |

Ghi chú cho luồng mục 6: sửa dấu `.privacy.json` trên overlay dở dang nằm trong
`pipeline/runner.py` (khối `finally`), không đụng `privacy/`.

### 7.4 Kết quả đo tốc độ trên máy kiểm chứng

Máy: cloud container, Intel Xeon @ 2,30 GHz, 4 luồng, CPU (không GPU), torch 2.15.0, ultralytics
8.4.220, trọng số `models/saferoad_street_yolo11n.pt`, imgsz 640. Video: 300 khung 1920x1080 (khung
mô phỏng phóng to, **không phải camera thật**, không có sự kiện nên không đo được độ trễ cảnh báo
ở đây). Mỗi cấu hình chạy 2 lần; máy dùng chung nên số dao động.

| Cấu hình | FPS xử lý (lần 1 / 2) | FPS đầu-cuối gồm đọc khung + ghi | Trễ khung trung vị / p95 (ms) | Phát hiện (ms/khung) | Làm mờ (ms) | Overlay (ms) |
|---|---|---|---|---|---|---|
| Lõi (`--no-overlay`) | 39,4 / 36,1 | 25,0 / 32,7 | 25–28 / 33–35 | 28–38 | – | – |
| Làm mờ + overlay | 27,8 / 23,0 | 24,8 / 21,0 | 36–44 / 56–62 | 28–33 | 4,1–4,6 | 7,0–7,9 |

Đọc kết quả: nút thắt là bước phát hiện (YOLO). Số trên khung mô phỏng ít xe nên **lạc quan hơn**
camera thật; số đã lưu trên đại lộ (14,9 FPS xử lý, 9,9 FPS đầu-cuối) mới là số nên dùng khi nói
về camera thật. Cần đo lại trên máy triển khai thật của nhóm bằng cùng lệnh.

---

## 8. Bàn giao

### 8.1 Bảng tổng hợp

| Mã | Vấn đề | Bằng chứng ban đầu | Thay đổi | Test / lệnh xác minh | Trước → sau | Còn thiếu |
|---|---|---|---|---|---|---|
| G1.1 | Không truy được mã sinh kết quả | `git_commit 5249dcc-dirty`, không có .git | `source_tree_sha256`, phiên bản torch/ultralytics/scipy trong reproducibility; `requirements-lock.txt`; CI đề xuất | `saferoad evaluate` | không truy được → băm mã nguồn | commit gốc của đội |
| G1.2 | Tái hiện số mô phỏng | evaluation.json | - | simulate + evaluate | 49/92, 49/64 → giống hệt | video thật [BỊ CHẶN] |
| G2.1 | F1 tập rỗng = 0 | `repro_scoring_old.out`; f1 0.0 trong evaluation_street_*_test.json | `f1_score`, hiển thị "không xác định" | `TestF1` | 0,0 → null | file video thật đã lưu chỉ đổi khi chạy lại evaluate-real |
| G2.2 | Thời lượng 0 / âm | NaN; −2,0/giờ | `validate_duration`, `per_hour` | `TestReconciliationDuration` | NaN/âm → lỗi đầu vào / null | - |
| G2.3 | Nhãn TTC = inf rơi khỏi dải | 44/54 nhãn near-miss trong bảng dải | dải cuối đóng, dòng loại có lý do | `TestTtcBands`, evaluate v2.2 | 44/54 → 54/54 | - |
| G2.4 | kappa_ok = true khi kappa không xác định | review_score_*.json | `kappa_status` 3 trạng thái | `TestKappaTriState` | "đạt" → "không xác định (11/11)" | - |
| G2.5 | "0 bỏ sót" vs "chưa rà" | CLI mặc định 0 | `miss_review.status`, recall chỉ khi đã rà | `TestMissReviewStates` | 0 → chưa rà / đã rà 0 / đã rà N | Hùng/Khôi xác nhận đã xem hết 441 s |
| G3 | Cổng chưa kiểm trên dữ liệu độc lập | `independent: false` | protocol + `independent_eval.py` + `--no-lane-gate` | `test_blind_eval.py` | - | video camera mới + nhãn mù 2 người |
| G4.1 | Cổng làm mất ca nhập làn chậm | `lane_gate_scenarios.json` | ngoại lệ nhập làn (tắt mặc định), `t_open`/`t_emit` | `test_lane_gate.py` | không nhiễu: bắt 2/6 (có cổng) vs 5/6 (không cổng) | quyết định bật cần video thật |
| G4.2 | Biên ngưỡng chưa khoá | test cũ 3 ca | 16 test biên + FPS | `test_lane_gate.py` | - | - |
| G4.3 | Pipeline phụ thuộc FPS | S5: +0,27 s → +0,70 s | ghi nhận | `lane_gate_scenarios.py` | - | đổi tham số khung → giây |
| G4.4 | CSDL không cập nhật khi gộp sự kiện | đọc mã | ghi nhận | - | - | sửa `EventStore` |
| G5.1 | Chưa tách lỗi theo bước | results.json không có quỹ đạo | `--trace-events` | `test_event_trace_export` | không có → có | chạy lại 441 s để lấy trace |
| G5.2 | Rò rỉ train/test | README 14/17 | `split_overlap_audit.py` | lệnh trên | - | bundle .pkl đại lộ để đếm ID |
| G7.1 | FPS dễ hiểu sai | 14,93 vs 9,87 thực | `wall_fps`, `decode_ms_median`, `benchmark_pipeline.py` | `test_completed_run_reports_wall_fps…` | - | đo trên máy demo (Modal) |
| G7.2 | 0 khung = thành công | FPS 1e9 | `RuntimeError` | test | - | - |
| G7.3 | Overlay dở mang dấu ẩn danh | `repro_robust_old.out` | xoá overlay dở, `status=failed` | test | có dấu → không có file | - |
| G7.4 | Hiệu chuẩn sai độ phân giải | chạy im lặng | `homography.frame_size` | test | im lặng → lỗi rõ | khai báo frame_size cho mvti/hangxanh |

Kết quả test: **241 passed** (`pytest -q -p no:cacheprovider`, 186 test cũ + 55 test mới/sửa;
log trong gói bàn giao).

### 8.2 Bốn câu hỏi

**1. Lỗi nào đã tái hiện và sửa thành công?**
(a) `scoring.summary_metrics`: TP=FP=FN=0 cho F1 = 0 → null (`TestF1`).
(b) `scoring.reconciliation`: thời lượng 0 sinh NaN, âm sinh tỉ lệ âm → lỗi đầu vào / null
(`TestReconciliationDuration`). (c) `scoring.ttc_bands`: nhãn TTC = +inf bị loại khỏi mọi dải
(10/54 nhãn near-miss trong bảng hiện tại) → đếm đúng một lần (`TestTtcBands`).
(d) `real_conflicts.score_reviewed`: `kappa_ok = true` khi kappa không xác định → ba trạng thái
(`TestKappaTriState`). (e) CLI `review-score` mặc định 0 bỏ sót → "chưa rà"
(`TestMissReviewStates`). (f) `pipeline/runner.py`: 0 khung báo thành công với FPS 10⁹; overlay
dở mang dấu ẩn danh; hiệu chuẩn sai độ phân giải chạy im lặng (`tests/test_robustness_v22.py`).
(g) Cổng cùng làn làm mất ca nhập làn chậm: tái hiện được trên quỹ đạo tổng hợp, có bản sửa nhưng
để tắt vì đánh đổi báo nhầm chưa kiểm trên video thật.

**2. Trên camera độc lập, hệ thống bắt đúng, báo nhầm, bỏ sót bao nhiêu lần?**
**Chưa đo được.** Không có video camera độc lập và chưa có nhãn mù. Dữ liệu thật duy nhất có nhãn
người là đoạn đại lộ 441 s (cùng camera, đã dùng để thiết kế cổng): bản hiện tại 2 cảnh báo, cả
hai bị 2 người gán "normal" ⇒ TP 0, FP 2 (16,3/giờ), FN 0 nếu xác nhận đã xem hết video; recall
không xác định vì 0 sự kiện thật.

**3. Phần nào vẫn cần con người hoặc dữ liệu bổ sung?**
* Video từ ít nhất một camera khác (lý tưởng có nhiều xe máy) + hiệu chuẩn camera đó.
* Hai người gán nhãn mù theo `docs/protocol_danh_gia_doc_lap_v1.md`.
* Xác nhận của Hùng/Khôi đã xem hết 441 s (G2.5).
* `data/processed/street/*` và `mvti/*` (video + .pkl), `models/yolo11n.pt` để chạy lại phần
  video thật, đếm ID chung train/test, đo đại lộ trên xe chưa thấy, lấy trace hai cảnh báo sai.
* Đề thi / rubric chính thức; workflow CI gốc; commit 5249dcc.

**4. Đội có thể khẳng định điều gì trước giám khảo?**
* Trên mô phỏng có đáp án 300 s: P = 49/92, R = 49/64, F1 = 0,628 - tái hiện được từ lệnh trong
  hướng dẫn, cùng mã băm bộ nhãn (`evaluation.json`, mục 1.4).
* Trên đoạn đại lộ 441 s, cùng camera: 11 cảnh báo của bản trước cổng đều bị 2 người đánh giá là
  bình thường; sau cổng còn 2 (cũng bình thường). Đây là **phân tích lỗi**, không phải kiểm thử
  độc lập (`lane_gate_check.json`).
* Cổng cùng làn loại báo nhầm xe song song và giữ ca bám đuôi cùng làn trong phạm vi ≈ 25-30 m
  từ camera, nhưng có thể làm mất/trễ ca xe máy nhập làn chậm (`lane_gate_scenarios.json`).
* Sự kiện được ghi sau đỉnh nguy hiểm trung vị 2,9 s; chỉ overlay tạm thời hiện trước đỉnh.
  **Không** khẳng định "cảnh báo sớm".
* Tốc độ demo đại lộ trên CPU: 14,9 FPS phần xử lý, 9,9 FPS đầu-cuối (đã lưu); số đo lại ở mục 7.4.
* **Không** khẳng định recall hay báo nhầm/giờ trên camera thật độc lập.
