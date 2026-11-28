# Kiểm thử làm mờ – SafeRoad AI v2.2

*Mã nguồn: [`privacy/anonymize.py`](../../src/saferoad/privacy/anonymize.py),
[`privacy/verify.py`](../../src/saferoad/privacy/verify.py) · Kiểm thử:
`tests/test_privacy_failsafe.py` · Video và số liệu: `scripts/make_privacy_demo.py` ·
Bản v2.1 giữ nguyên để so sánh: `scripts/privacy_v21_reference.py`*

## 0. Tóm tắt

Bản v2.1 bịt được lỗ hổng "detector hụt thì lộ" nhưng đổi lại **che quá tay**: trung
bình che 50% khung hình và **che kín cả camera** 68–72 frame trong mỗi video 20 giây
(2,3–2,4 giây). Bản v2.2 thiết kế lại theo hướng "che đúng chỗ, hỏng thì che thêm
đúng chỗ hỏng", không che cả khung trừ khi thật sự không còn cách nào khác.

Trên cảnh mô phỏng, 3 seed, cùng ngưỡng đo 0,35:

| | Vùng nhạy cảm bị lộ | Diện tích khung bị che | Frame che kín cả camera | Đối tượng còn theo dõi được |
|---|---|---|---|---|
| v2.0 (che theo bbox) | 39,7–49,6% | 0,7–0,9% | 0 | 90,9–92,3% |
| v2.1 + vùng theo hiện trường | 0,19–0,44% | 49,3–50,2% | 68–72 | 70,3–79,2% |
| **v2.2 mặc định** | **0 / 26 509 vùng** | **6,2–6,5%** | **8** (chỉ lúc ánh sáng đổi đột ngột) | **87,6–90,5%** |

Kết quả trên video thật **chưa có** (mục 7). Đây là số liệu mô phỏng, không được trích
dẫn như kết quả thực địa.

## 1. Đo lại bản v2.1: che quá tay ở đâu

Phản hồi của nhóm ("vùng làm mờ quá lớn, còn hiện tượng che kín toàn bộ camera") đã
được đo lại trên chính video minh hoạ, và đúng như phản ánh:

| Nguyên nhân trong v2.1 | Hậu quả đo được |
|---|---|
| Bbox thấp hơn `small_box_px = 64` px thì che **cả bbox**. Trên camera 720p, 64–81% đối tượng thấp hơn 64 px. | Đa số xe/người bị che kín cả thân |
| Lề 20% quanh mọi vùng, lề nới thêm 3% mỗi frame mất dấu, giữ tới 30 frame | Vùng che phình to dần khi detector hụt |
| Vùng theo hiện trường: dải xa 30% + dải mép 2% luôn bị che | Riêng hai dải này đã chiếm khoảng 1/3 khung |
| Che kín cả khung khi: ảnh tối (`too_dark`, 30 frame), số detection sụt (`detection_dropout`, 7–11 frame, kể cả khi xe chỉ đơn giản là đi hết), detector lỗi (1 frame), rồi **giữ thêm 10 frame** sau mỗi lần (`fallback_hold`, 30 frame) | 68–72 frame che kín / 600 frame |

## 2. Thiết kế v2.2: che theo tầng

| Tầng | Làm gì | Bịt ca hụt nào | Tham số (`privacy:` trong YAML) |
|---|---|---|---|
| 1. Vùng vừa khít | Chỉ che dải biển số (45–98% chiều cao bbox xe, rộng 75% bbox; xe hai bánh rộng 80%) và vùng đầu (22% trên cùng bbox người, nhô lên trên mép bbox 10%). Lề 8% + 7 px; cạnh tối thiểu 10 px. Nóc xe, kính, thân người, chân **không bị che**. | bbox lệch vài pixel, vật nhỏ ở xa | `plate_band`, `plate_width`, `face_ratio`, `pad`, `pad_px`, `min_region_px` |
| 2. Bám vết khi mất dấu | Che tiếp dải biển số/đầu (không phải cả bbox) ở vị trí dự đoán. Lề nới 2 px + 0,5×tốc độ mỗi frame, có trần. Vật đang chạy giữ 15 frame (0,5 s); vật đứng yên giữ 150 frame (5 s); **vật bị che khuất trong bbox của vật khác giữ 90 frame (3 s)**. | hụt ngắt quãng, che khuất, NMS gộp hai bbox | `hold_frames`, `hold_static_frames`, `hold_occluded_frames`, `hold_growth_px`, `hold_growth_cap` |
| 3. Chống rung bbox | Với vết đã ổn định (≥ 3 lần thấy), nếu bbox frame này lệch khỏi vị trí dự đoán > 2 px thì che **hợp** của cả hai. Vết ổn định không thêm vùng nào. | bbox co/giật trong 1 frame | `track_union` |
| 4. Lớp chuyển động | Camera cố định: trừ nền MOG2 ở 320 px ngang, bỏ phần đã có detection/bám vết, còn khối nào đang chuyển động thì che khối đó. Tự vô hiệu khi > 45% khung là tiền cảnh (rung camera, đổi cảnh) và học lại nền. | vật detector **không bao giờ thấy**; detector lỗi cả khung | `motion`, `motion_warmup`, `motion_min_area`, `motion_max_fg` |
| 5. Che toàn khung | Chỉ khi (a) detector lỗi **và** lớp chuyển động chưa sẵn sàng/đang vô hiệu, hoặc (b) độ sáng toàn cảnh đổi đột ngột > 25% so với trung bình trượt (đèn bật/tắt, máy ảnh tự đổi phơi sáng), giữ thêm 3 frame để nền học lại. Đổi sáng từ từ (mây, chiều tối) không kích hoạt. | sự cố mà không tầng nào còn tin được | `fallback`, `light_change_fallback`, `fallback_hold` |

Thay đổi so với v2.1: số detection sụt **chỉ ghi nhận** (`dropout_events`), không còn che
kín khung; ảnh tối **không** che kín khung theo mặc định (`min_brightness: 0`, vẫn bật lại
được); dải xa/dải mép tắt theo mặc định (vẫn dùng được cho vùng như vỉa hè, cửa nhà).

Cách che không đổi: khảm (ô ≥ 8 px và ≈ 1/3 cạnh vùng) rồi mờ Gaussian. Khảm làm mất
hẳn thông tin trong ô nên không khôi phục được, nhưng giữ màu trung bình, nên xe/người
vẫn hiện thành khối màu chuyển động và người xem vẫn thấy quỹ đạo.

## 3. Phép đo tự động: đo được gì, không đo được gì

`verify.detail_retention(gốc, đầu_ra, vùng)` = hệ số tương quan của thành phần cao tần
(nét chữ, đường viền mắt) giữa vùng gốc và vùng đầu ra, nhân với tỉ lệ năng lượng cao
tần còn lại. Vùng không che ≈ 1; vùng khảm ≈ 0. **Lớn hơn 0,35 thì tính là lộ.**

Nó phát hiện được: vùng biển số/mặt còn giữ nét ở đúng chỗ, kể cả khi chỉ lộ một phần.

Giới hạn đã biết:

* **Cần nhãn chuẩn.** Phải biết chính xác vùng biển số/mặt ở đâu, nên chỉ đo được
  trên cảnh mô phỏng hoặc video đã gán nhãn tay.
* **Báo nhầm ở mép.** Hai hàng điểm ảnh mép trên tấm biển (chữ không đọc được) đã cho
  điểm 0,378, vượt ngưỡng. Vì vậy mọi vùng bị đánh dấu đều được xem lại bằng mắt (mục 5).
* **Không đo "đọc được".** Điểm cao chưa chắc đọc được chữ; điểm thấp cũng chưa chắc
  an toàn tuyệt đối với người quen biết đối tượng. Phép đo là sàng lọc, không thay
  người rà soát.
* **Không đo nhận dạng gián tiếp.** Màu xe, dáng người, thời gian và địa điểm vẫn có
  thể giúp người quen nhận ra. Đây là rủi ro chính sách, xử lý bằng phân quyền và thời
  hạn lưu (xem `KIEM_SOAT_TRUY_CAP.md`, `CHINH_SACH_LUU_XOA.md`), không phải bằng làm mờ.
* **Kết cấu mô phỏng khác thật.** Biển số giả "SIM-xxx" và mặt giả có độ tương phản cao,
  dễ đo hơn biển số bẩn, mặt nghiêng ngoài đời.

Đo che quá tay (mới trong v2.2):

* `mean_masked_area`: tỉ lệ diện tích khung bị che, trung bình.
* `full_frame_frames`: số frame che kín cả khung.
* `trajectory_observable_rate`: tỉ lệ (đối tượng, frame) mà trên video **đã che**, đối
  tượng vẫn hiện thành khối khác nền đúng vị trí: ≥ 30% điểm ảnh trong bbox khác nền
  trống, trọng tâm lệch < 25% đường chéo. Frame che kín tính là 0.
* `mean_object_visible`, `area_weighted_object_visible`: phần thân đối tượng **không bị che
  chút nào** (rất khắt khe: chỉ cần bị khảm là tính là mất).

## 4. Kết quả trên cảnh mô phỏng

Cảnh 20 s, 600 frame, 1280×720. Mỗi đối tượng được vẽ thêm biển số giả hoặc mặt giả.
Biển số đặt ngẫu nhiên ở 46–92% chiều cao và lệch tâm ±12% bề ngang, để mô phỏng camera
chưa hiệu chỉnh. Detector giả lập hụt theo kiểu thực tế:

* hụt theo cụm (bắt đầu hụt 8%, đã hụt thì 75% hụt tiếp);
* mỗi cạnh bbox lệch ngẫu nhiên theo phân phối chuẩn, độ lệch chuẩn 4 px (thỉnh thoảng
  lệch 13–16 px ở đuôi phân phối);
* bỏ qua vật thấp hơn 34 px;
* mất toàn bộ detection 0,5 s (9,0–9,5 s);
* ném lỗi ở 12 s;
* ánh sáng còn 12% trong 1 s (14,5–15,5 s).

Mọi bản chạy cùng cảnh, cùng detector giả, cùng ngưỡng 0,35. Ở seed 11, v2.0 và v2.1
cho lại **đúng** số đã lưu trước đây (3 313 / 25 / 60).

| Seed | Bản | Vùng lộ | Frame có vùng lộ | Diện tích che | Frame che kín | Còn theo dõi được | Thân không bị che (TB / theo diện tích) |
|---|---|---|---|---|---|---|---|
| 11 | v2.0 | 3 313 / 8 347 (39,69%) | 521 (86,8%) | 0,9% | 0 | 91,7% | 78,4% / 76,0% |
| | v2.1 không vùng cố định | 60 (0,72%) | 39 (6,5%) | 22,0% | 68 | 80,4% | 8,9% / 10,2% |
| | v2.1 + vùng theo hiện trường | 25 (0,30%) | 24 (4,0%) | 50,0% | 68 | 79,2% | 8,2% / 9,8% |
| | **v2.2** | **0** | **0** | **6,4%** | **8** | **90,5%** | 20,6% / 17,1% |
| 23 | v2.0 | 4 320 / 8 714 (49,58%) | 532 (88,7%) | 0,7% | 0 | 90,9% | 75,1% / 75,0% |
| | v2.1 không vùng cố định | 55 (0,63%) | 42 (7,0%) | 21,6% | 69 | 73,5% | 5,0% / 8,3% |
| | v2.1 + vùng theo hiện trường | 38 (0,44%) | 34 (5,7%) | 49,3% | 69 | 70,3% | 4,4% / 7,3% |
| | **v2.2** | **0** | **0** | **6,2%** | **8** | **87,6%** | 8,6% / 11,5% |
| 37 | v2.0 | 4 376 / 9 448 (46,32%) | 532 (88,7%) | 0,8% | 0 | 92,3% | 76,1% / 76,0% |
| | v2.1 không vùng cố định | 22 (0,23%) | 20 (3,3%) | 23,3% | 72 | 74,5% | 3,0% / 5,7% |
| | v2.1 + vùng theo hiện trường | 18 (0,19%) | 17 (2,8%) | 50,2% | 72 | 72,7% | 2,6% / 5,2% |
| | **v2.2** | **0** | **0** | **6,5%** | **8** | **90,5%** | 9,6% / 9,7% |

Cách đọc bảng:

* **Che kín cả camera:** v2.2 còn đúng 8 frame mỗi video. Đó là 2 lần ánh sáng đổi đột
  ngột (vào và ra đoạn tối), mỗi lần 1 frame cộng 3 frame giữ. Mất toàn bộ detection 0,5 s
  và detector ném lỗi **không còn** gây che kín: bám vết và lớp chuyển động lo phần đó.
* **Theo dõi quỹ đạo:** v2.2 giữ 87,6–90,5% (video không che: 90,9–92,3%), nghĩa là che
  gần như không làm mất khả năng quan sát chuyển động. v2.1 mất 12–21 điểm phần trăm, chủ
  yếu vì các frame che kín.
* **Thân không bị che** của v2.2 vẫn thấp (9–21%). Lý do: phần lớn xe trong cảnh nhỏ (64–81%
  thấp dưới 64 px), lề 7 px mỗi phía chiếm gần hết xe nhỏ, và dải biển số phải rộng vì
  biển được đặt ngẫu nhiên trên 46–92% chiều cao. Xe bị khảm vẫn thấy được dưới dạng khối
  màu (cột "còn theo dõi được"). Với camera thật đã hiệu chỉnh `plate_band` (mục 8), dải
  này hẹp lại đáng kể.
* Tracking, TTC và PET chạy trên frame gốc trong bộ nhớ, **không** bị ảnh hưởng bởi việc che.

Số liệu chi tiết: `data/outputs/privacy_demo_report{,_seed23,_seed37}.json`. Tái tạo:

```bash
python scripts/make_privacy_demo.py                       # seed 11 + dựng video
python scripts/make_privacy_demo.py --seed 23 --no-video  # chỉ số liệu
python scripts/make_privacy_demo.py --seed 37 --no-video
```

Video: `docs/assets/privacy_demo.mp4` (v2.2, đủ độ phân giải, có dấu ẩn danh) và
`docs/assets/privacy_demo_compare.mp4` (ba cột v2.0 | v2.1 | v2.2, có số đếm theo thời
gian thực ở đầu mỗi cột).

## 5. Từng vùng bị đánh dấu: xem lại, tìm nguyên nhân, sửa, khoá bằng test

Lần chạy v2.2 đầu tiên trên 3 seed còn **11 vùng** bị đánh dấu. Toàn bộ được cắt ảnh
(`data/outputs/privacy_v22_flags_before_fix_seed*.jpg`), xem bằng mắt và truy ngược về
detector. Bảng đầy đủ: `data/outputs/privacy_v22_flag_review.csv`. Gom theo đối tượng:

| Seed | Đối tượng | Frame | Loại, cỡ | Vị trí (x, y) | Ánh sáng / detector cả khung | Xem ảnh cắt (Claude) | Nguyên nhân |
|---|---|---|---|---|---|---|---|
| 11 | #34 người đi bộ | 585 | mặt 10×7 px | 425, 291 | bình thường / ok | Chỉ còn tóc trên đỉnh đầu, không nhận ra mặt | A |
| 23 | #2 xe máy (phần lớn thời gian đứng chờ) | 90, 162, 187, 235, 259, 305 (6 frame rời nhau) | biển 27×9 px | 80–140, 506 | bình thường / ok | Chỉ còn mép trên tấm biển, chữ không đọc được | A |
| 23 | #2 (người lái) | 315 | mặt 25×13 px | 149, 476 | bình thường / ok | **Lộ một phần:** tóc và mép trên mắt | A |
| 23 | #11 xe máy | 269 | mặt 5×9 px | 599, 216 | bình thường / ok | **Lộ một phần:** hàng mắt của mặt rất nhỏ | A |
| 23 | #14 xe máy | 358 | biển 18×6 px | 577, 230 | bình thường / ok | **Lộ một phần:** nửa trên chữ biển số | B |
| 37 | #15 xe máy | 566 | biển 27×9 px | 56, 487 | bình thường / ok | Chỉ còn mép trên tấm biển, chữ không đọc được | A |

Không vùng nào rơi vào đoạn tối, đoạn mất detection hay frame detector lỗi. Cả 11 đều ở
frame detector chạy bình thường. Mục "xem ảnh cắt" là nhận định của Claude; **cần một
người trong nhóm xác nhận lại** trên các ảnh cắt.

**Nguyên nhân A, 10 vùng: bbox giật/co trong đúng 1 frame.** Ví dụ seed 23 frame 269:
bbox thật cao 43 px nhưng detector trả mép trên tụt 14 px (1/3 chiều cao). Vùng đầu suy
từ bbox trượt xuống, lộ hàng mắt. Lề 7 px không đủ cho sai số cỡ đó.
→ Sửa: tầng 3 (`track_union`).
→ Test: `test_one_frame_bbox_jump_still_covers_face`. Test chứng minh khi tắt tầng 3 thì
lộ, bật thì không, và vết ổn định không làm tăng vùng che.

**Nguyên nhân B, 1 vùng: xe bị che khuất quá hạn giữ.** Xe máy #14 chạy sát một ô tô,
detector bỏ sót xe máy hơn 0,5 s (đúng kiểu NMS gộp hai bbox chồng nhau). Hết 15 frame giữ,
còn lớp chuyển động lại coi vùng trong bbox ô tô là "đã biết" nên bỏ qua.
→ Sửa: `hold_occluded_frames = 90`. Giữ vùng che khi vị trí dự đoán nằm ≥ 50% trong bbox
của một đối tượng khác đang được thấy.
→ Test: `test_occluded_object_held_while_covering_object_detected`. Tắt thì lộ, bật thì không.

Sau khi sửa, chạy lại cả 3 seed: **0 vùng bị đánh dấu**. 11 vùng trên đều được che kín
hoàn toàn (tỉ lệ phủ 1,0, điểm ≤ 0,005, cột `retention_after` trong CSV). Đổi lại diện
tích che tăng nhẹ, từ 6,0–6,2% lên 6,2–6,5% khung.

Để đối chiếu, v2.1 có 81 vùng bị đánh dấu trên 3 seed (25 + 38 + 18). Phần lớn là các frame
lẻ trên xe nhỏ, nơi vùng che lệch khỏi biển số. Ngoài ra có 3 chuỗi 7–9 frame liên tiếp
không lớp nào che (seed 11 #17 frame 352–359, #40 frame 556–562; seed 23 #19 frame 517–525):
đó là vật detector không lần nào thấy. Ở v2.2, lớp chuyển động bắt được các vật này.

## 6. Ca kiểm thử tự động

`tests/test_privacy_failsafe.py` có 42 ca, toàn bộ bộ kiểm thử 202 ca, đều đạt trên cả
OpenCV 4.10 và 5.1. Kiểm thử khoá **cả hai chiều**: không lộ, và không che quá tay.

| Nhóm | Ca chính |
|---|---|
| Thước đo | Vùng không che bị tính là lộ; vùng khảm không lộ; 3 cách che đều xoá chữ trên biển lớn; gợn sáng mờ không bị tính là đọc được |
| Che vừa khít | Nóc xe (30% trên) không bị che, che < 75% bbox xe; chân người không bị che; xe 60×50 px còn thấy 20% trên; vật 14×12 px vẫn có vùng che tối thiểu; bbox lệch 8/10 px vẫn phủ biển số |
| Detector hụt | Hụt ngắt quãng: v2.0 lộ, v2.2 không lộ và không che kín khung; vùng dự đoán bám theo xe chạy nhanh; vùng giữ là dải biển số, không phải cả bbox; hết hạn giữ thì thôi; vật đứng yên giữ 2 s không lộ; vật chạy giữ ngắn; **bbox giật 1 frame** (hồi quy, mục 5); **xe bị che khuất 40 frame** (hồi quy, mục 5); vật detector không bao giờ thấy bị lớp chuyển động bắt, chỉ che theo khối (< 25% khung) |
| Không che kín camera | Detector lỗi → lớp chuyển động, không che kín; trước khi nền học xong hoặc tắt lớp chuyển động → che kín (đúng thiết kế); lưu lượng sụt không che kín; ảnh tối không che kín (vẫn bật được); rung camera vô hiệu lớp chuyển động; lớp chuyển động hồi phục sau đổi sáng trong 8 frame; chế độ bỏ frame; giữ che kín rồi hồi phục |
| Video và dấu ẩn danh | Detector lỗi giữa video vẫn ra file hoàn chỉnh có dấu; ngắt giữa chừng (kể cả Ctrl+C) không để lại file lẫn dấu; dấu ràng SHA-256, tráo file thì mất hiệu lực; dấu "mô phỏng" riêng |
| Tích hợp pipeline | `min_box_area` không làm sót vùng che; ghi overlay video thật tự bật ẩn danh; cờ `allow_unblurred_output` bị bỏ qua với detector thật, chỉ có hiệu lực với dữ liệu phát lại từ mô phỏng; pipeline hỏng giữa chừng không ghi dấu |
| Phân quyền (`tests/test_retention_access.py`) | Khách xem được video mô phỏng có dấu "mô phỏng" hợp lệ, không xem được video khác |

## 7. Video thật

**Chưa có kết quả đo trên video thật.** Máy chạy trên đám mây không có video thật của
nhóm và không chạy được YOLO thật (thiếu bản PyTorch cho Python 3.13). Mọi con số ở trên
đều là mô phỏng. Quy trình đo khi có video:

1. Chạy `saferoad anonymize --source <video> --out <tên>_anon.mp4 --audit`.
2. Lấy ngẫu nhiên khoảng 300 frame, gán tay hộp biển số/mặt (CVAT), chạy
   `verify.audit_frames`. Ngưỡng chấp nhận đề xuất: 0 vùng lộ đọc được sau khi người xem lại.
3. Ghi riêng: diện tích che, số frame che kín, lý do che kín (`fallback_reasons` trong
   file dấu `.privacy.json`).
4. Báo cáo kết quả video thật **tách riêng** khỏi bảng mô phỏng ở mục 4.

## 8. Hiệu chỉnh theo camera

* `pad_px` khoảng 2 lần độ lệch chuẩn sai số bbox của detector thật (đo trên vài trăm bbox
  đã gán nhãn). Mặc định 7 px được chọn cho detector giả có độ lệch chuẩn 4 px; các lần
  lệch lớn bất thường trong 1 frame do tầng 3 bù.
* `plate_band`, `plate_width`: đo vị trí biển số thật trong bbox trên 50–100 xe của từng
  camera rồi thu hẹp. Mặc định 0,45–0,98 là mức an toàn cho camera chưa hiệu chỉnh.
* `motion: false` cho camera di động (camera hành trình, drone). Khi đó detector lỗi sẽ
  che kín khung, vì không còn lớp nào thay được.

## 9. Rủi ro còn lại

* **Vật đứng yên mà detector không lần nào thấy.** Lớp chuyển động không thấy vật đứng
  yên, và vật có mặt ngay từ lúc bắt đầu sẽ bị học vào nền. Lớp bù: vùng cố định
  (`zones`) cho chỗ đỗ xe, vỉa hè; bộ dò thứ hai; và **người xem lại trước khi công bố
  bất kỳ video nào**.
* **Bbox lệch kéo dài nhiều frame** (lệch có hệ thống, không phải giật 1 frame): tầng 3
  không bù, phải hiệu chỉnh `pad_px` theo mục 8.
* **8 frame che kín khi đổi sáng đột ngột** vẫn còn, có chủ đích: lúc đó cả detector lẫn
  lớp chuyển động đều không tin được. Có thể tắt bằng `light_change_fallback: false` nếu
  chấp nhận rủi ro.
* **Nhận dạng gián tiếp** (màu xe, dáng người, giờ, địa điểm): không giải quyết bằng làm
  mờ (mục 3).
* **Haar** (tầng tuỳ chọn): báo nhầm và bỏ sót, nhất là mặt nghiêng. OpenCV 5 đã chuyển
  Haar sang gói contrib, nên với OpenCV 5 lớp này tự tắt và báo trong log.
