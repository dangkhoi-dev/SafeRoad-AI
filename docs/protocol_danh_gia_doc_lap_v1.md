# Protocol đánh giá mù trên camera độc lập (v1, 28/11/2026)

Mục đích: đo lại cổng cùng làn và toàn bộ luồng cảnh báo trên video **chưa từng dùng để chỉnh
thuật toán**, sao cho mỗi con số TP/FP/FN, precision, recall, báo nhầm/giờ đều lần ngược được
tới video, nhãn người và cấu hình đã khoá. Kết quả cũ trên đoạn đại lộ 441 s
(`data/outputs/lane_gate_check.json`, `independent: false`) giữ nguyên làm **bằng chứng phân
tích lỗi**, không dùng làm kết quả kiểm thử độc lập.

## 1. Khoá cấu hình (làm trước khi mở video mới)

```
python scripts/independent_eval.py lock --config configs/<camera>.yaml --out data/outputs/independent/config_lock.json
```

File khoá ghi: hash file cấu hình, hash trọng số, hash mã nguồn `src/saferoad`, git commit (nếu
có), detector (backend, imgsz, conf, min_box_area), tham số tracking, cổng cùng làn (góc 30°,
rẽ 45°/s, lệch ngang 1,75 m, ngoại lệ nhập làn), ngưỡng TTC/PET/khoảng cách/tốc độ tiếp cận,
số điểm hiệu chuẩn, dung sai ghép (2 s, 150 px). Lệnh từ chối ghi đè file khoá đã có. Sau khi
khoá, **không chỉnh tham số theo video kiểm thử**; mọi thay đổi phải làm trên tập phát triển rồi
mở một vòng đánh giá mới với file khoá mới.

## 2. Chọn video

| Mức độc lập | Ý nghĩa | Ghi trong manifest |
|---|---|---|
| `independent_camera` | Camera/địa điểm chưa dùng để hiệu chuẩn, chọn ngưỡng, fine-tune, phân tích lỗi | ưu tiên |
| `same_camera_other_time` | Cùng camera đại lộ, đoạn thời gian khác | phải ghi rõ, không gọi là "camera độc lập" |
| `same_clip` | Đoạn đã dùng để phân tích lỗi (441 s) | chỉ là bằng chứng phân tích lỗi |

Mỗi clip ghi: nguồn + giấy phép, camera, thời lượng, điều kiện quay (ngày/đêm, mưa, độ cao,
góc, độ phân giải), phạm vi đã rà. Video liên tục (`continuous`) dùng để tính báo nhầm/giờ.
Clip chủ động chọn vì có sự kiện hiếm (`curated`) chỉ dùng tính recall và **không** gộp vào báo
nhầm/giờ. Mẫu: `docs/templates/manifest_danh_gia_doc_lap.yaml`.

Lưu ý hiệu chuẩn: camera mới cần hiệu chuẩn riêng (`saferoad calibrate`) và khai báo
`homography.frame_size`; pipeline từ chối chạy video khác độ phân giải lúc hiệu chuẩn.

## 3. Gán nhãn mù (hai người, độc lập)

1. Mỗi người xem **toàn bộ** phạm vi video dùng để tính recall **trước khi** thấy danh sách cảnh
   báo của hệ thống (không mở `review_candidates_*.csv`, không xem overlay).
2. Ghi mỗi sự kiện vào CSV theo mẫu `docs/templates/nhan_su_kien_mu.csv`: mốc đỉnh, bắt đầu,
   kết thúc (giây), vị trí điểm xung đột (pixel), loại hai phương tiện, loại sự kiện
   (`near_miss`, `collision`, `harsh_brake_avoid`, `other_conflict`), lý do, người gán, và
   `watched_full_range = yes` khi đã xem hết. Không thấy sự kiện nào: vẫn lưu một dòng chỉ có
   tên người + `watched_full_range = yes` để phân biệt "đã rà, 0 ca" với "chưa rà".
3. `scripts/independent_eval.py score` ghép nhãn hai người (cùng loại xe, lệch ≤ 2 s, ≤ 150 px).
   Nhãn chỉ có ở một người hoặc khác loại sự kiện là **bất đồng**: hai người ngồi lại xem lại,
   ghi kết luận, rồi chấm lại. Không lấy trung bình. Clip còn bất đồng hoặc chưa ai khai báo xem
   hết video thì **không** được chấm (trạng thái `bat_dong` / `cho_nhan`).
4. Sau khi chốt nhãn mới được mở danh sách cảnh báo để rà các cảnh báo không khớp nhãn nào (để
   ghi lý do FP, không sửa nhãn chuẩn).

## 4. Chạy bật/tắt cổng trên cùng đầu vào

```
python -m saferoad run --config configs/<camera>.yaml --source <video> --no-overlay --no-db --trace-events 3 --output data/outputs/independent/<clip>/gate_on
python -m saferoad run --config configs/<camera>.yaml --source <video> --no-overlay --no-db --trace-events 3 --no-lane-gate --output data/outputs/independent/<clip>/gate_off
```

`--trace-events 3` lưu quỹ đạo hai xe ±3 s quanh mỗi cảnh báo để truy nguyên lỗi (mục 5 góp ý).

## 5. Ghép và báo cáo

* Ghép một-một theo lệch thời gian tăng dần, trong dung sai đã công bố, loại xe phải khớp
  (không phân biệt thứ tự). Một sự kiện thật chỉ tính TP **một lần**; cảnh báo thứ hai trên cùng
  sự kiện là FP và mang cờ `duplicate_of`.
* Báo cáo theo camera và theo loại clip: thời lượng, số sự kiện thật, TP, FP, FN, precision,
  recall, F1, báo nhầm/giờ (chỉ video liên tục). F1 `null` = không xác định (TP = FP = FN = 0).
* So bật/tắt: `false_alarms_removed`, `true_events_lost_by_gate`, `true_events_kept`.
* Chưa có sự kiện thật độc lập: recall ghi **"chưa đo được"**, không ghi 0 hay 100 %.

## 6. Trạng thái hiện tại

Chưa có video từ camera độc lập và chưa có nhãn mù: công cụ, mẫu biểu và test đã sẵn
(`tests/test_blind_eval.py`); kết quả đánh giá độc lập ở trạng thái **chờ dữ liệu**.
