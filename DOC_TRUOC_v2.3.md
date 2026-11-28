# SafeRoad AI v2.3: đọc trước (bản giao nhanh 28/11/2026)

Bản này trả lời bản đánh giá khắt khe v2.2 (quyền riêng tư video). Phần **P0 sửa bằng code đã xong**.
Phần P1 và tài liệu pháp lý **chưa làm** (danh sách ở cuối).

## 1. Đối chiếu với yêu cầu gốc

| Yêu cầu | Tình trạng | Ở đâu |
|---|---|---|
| Kiểm thử các ca làm mờ thất bại | Xong. Có test cho detector hụt, detector sập, cảnh tối, xe dừng, người đi sau xe buýt, 3 người trên xe máy và kính lái. Khi detector lỗi, hệ thống che toàn khung. | `tests/test_privacy_*.py`, `scripts/make_privacy_demo.py` |
| Tối thiểu hoá lưu trữ | Phần lớn xong. Video tải lên bị xoá ngay sau xử lý, kể cả khi lỗi, huỷ hoặc quá cỡ (F7). Kết quả job xoá sau 24 giờ; có lệnh `saferoad purge`. | `configs/retention.yaml`, `docs/privacy/CHINH_SACH_LUU_XOA.md` |
| Phân quyền video | Xong. Có 4 vai trò; không ai xem được video gốc. Video chỉ phát khi có dấu **ký Ed25519** khớp SHA-256 (F8). Khách chỉ thấy số liệu gộp theo ô 10 m × 15 phút, k ≥ 5 (F10). Gói deploy dùng danh sách cho phép và được quét trước khi đẩy (F9). | `docs/privacy/KIEM_SOAT_TRUY_CAP.md`, `src/saferoad/privacy/marker.py`, `scripts/deploy_bundle.py` |
| Không xử phạt cá nhân | Xong. Không có OCR hay nhận diện mặt (có test khẳng định), không có API tra biển số, khách không thấy dữ liệu theo từng xe. | `docs/privacy/CAM_KET_KHONG_XU_PHAT.md` |
| Minh chứng: video đã che | Có video mô phỏng đã che và đã ký dấu. **Chưa có** video thật đã che kèm 2 người duyệt: nhóm phải tự làm. | `docs/assets/` |

## 2. Đã sửa trong v2.3

* **F3:** kiểm toán Haar không còn "fail-open". Khi lỗi, lệnh trả mã 3 và không phát hành video.
* **F4:** thêm vùng che kính lái cho xe rộng từ 140 px trở lên. Dải đầu người lái xe hai bánh rộng hơn, che được ca 3 người trên một xe.
* **F5:** người đi trong khung một xe buýt đang đứng yên không còn bị loại khỏi lớp chuyển động.
* **Xe dừng lúc detector hụt:** vùng che được giữ bằng neo và tìm mẫu.
* **Cảnh tối (seed 101):** lớp chuyển động được chuẩn hoá độ sáng. 25 khung đầu video được che toàn khung trong lúc lớp chuyển động còn đang học.
* **F7:** file tải lên dở dang, quá cỡ hoặc bị huỷ đều bị xoá. File tải lên nằm trong `data/jobs/incoming/`, nơi lệnh purge quét được.
* **F8:** dấu `.privacy.json` được ký Ed25519. Video chỉ được coi là mô phỏng khi dấu có `source=simulator` và chữ ký hợp lệ, không còn suy ra từ loại detector.
* **F9:** gói deploy theo danh sách cho phép. HF Space để private theo mặc định. Trang tĩnh chỉ xuất video mô phỏng có chữ ký. Danh sách người dùng nằm trong secret `SAFEROAD_ACCESS_JSON`.
* **F10:** API công khai chỉ trả số liệu gộp.
* **E2:** bản `_web.mp4` cũng phải có dấu hợp lệ. Trạng thái dấu được cache, không băm lại ở mỗi request.

## 3. Kết quả kiểm thử (con số thật, chưa làm tròn đẹp)

* Test tự động: **330 qua, 1 lỗi**. Test lỗi là `test_missing_weights_message`, chỉ lỗi vì máy cloud không cài `ultralytics`; trên máy nhóm test này qua.
  Riêng 138 test về riêng tư, phân quyền và deploy: qua hết.
* **Kiểm tra trên seed giữ kín (tạm thời, mới xong 15 đến 16 trên 30 seed):** code được khoá trước khi chạy và mỗi seed chỉ chạy một lần. Chi tiết trong `data/outputs/privacy_heldout_v23_interim.json`.

| Mức lỗi detector | Vùng lộ / tổng vùng | Cận trên 95% | Đối tượng lộ | Seed có lộ | Diện tích che (sau khởi động) |
|---|---|---|---|---|---|
| v22 (mô hình lỗi của người đánh giá) | 11 / 134.659 | 0,014% | 3 / 363 | 2 / 16 | 12,9% (9,2%) |
| YOLO tinh chỉnh đại lộ | 50 / 128.113 | 0,049% | 11 / 344 | 9 / 15 | 15,1% (11,4%) |
| YOLO tinh chỉnh MVTI | 4 / 128.113 | 0,007% | 3 / 344 | 3 / 15 | 14,0% (10,2%) |
| YOLO gốc chưa tinh chỉnh | 334 / 128.113 | 0,285% | 33 / 344 | 13 / 15 | 17,1% (13,5%) |

**Nói thẳng:**

* **Chưa đạt 0 lộ** trên seed giữ kín.
* Với detector gốc chưa tinh chỉnh, mức lộ cao. Không được dùng detector đó cho video thật.
* Diện tích che tăng so với v2.2 (khoảng 6%). Đó là cái giá để giảm lộ. Mỗi clip 20 giây có 33 khung bị che toàn bộ: 25 khung khởi động và 8 khung do detector lỗi.
* Lượt so sánh với v2.2 gốc bị lỗi cấu hình (script tự nạp code v2.3), nên **chưa có số so sánh**.

## 4. Nhóm cần làm

1. Chạy `pip install -e .` (bản này cần thêm gói `cryptography`).
2. Chạy `python -m saferoad marker init --owner "<tên nhóm>"` để tạo khoá ký riêng của nhóm.
   File `configs/marker_signing.key` là bí mật, **không commit**.
   Có thể thu hồi khoá phát hành của Claude bằng cách thêm `revoked: true` vào mục đó trong `configs/privacy_trust.yaml`.
3. Ký video đã che sau khi một người đã xem lại: `python -m saferoad marker sign --reviewed-by <tên> <video>_anon.mp4`.
   Video chưa ký sẽ không được dashboard phát.
4. Trên HF hoặc Modal: đặt secret `SAFEROAD_ACCESS_JSON`, có nội dung là file `access_users.json` (chỉ chứa mã băm).
5. Mỗi lần `results.json` thay đổi, chạy `python -m saferoad public-view` rồi mới dựng trang tĩnh.
6. Chép `.github/workflows/ci.yml` bằng tay.
7. **A2 (Claude không làm thay được):** 2 người rà soát video thật đã che, ghi tên, ngày, số khung đã xem và kết luận.
   Phần này thay cho cột "Xem ảnh cắt (Claude)".

## 5. Chưa làm trong bản này

* **Lưu/xoá:**
  * quy tắc cho `own-footage/*.MOV`, `data/processed`, `data/yolo_*` (mẫu đường dẫn hiện còn phân biệt hoa thường);
  * xoay vòng nhật ký, cắt IP, chuỗi băm chống sửa lén.
* **Xoá theo yêu cầu:** `DELETE /api/jobs` và lệnh `forget` cho thủ tục 72 giờ.
* **Phân quyền và tải lên:**
  * ô đồng ý và thông báo máy chủ đặt ở Mỹ khi tải lên;
  * token có hạn dùng;
  * tên người rà soát lấy từ tài khoản đăng nhập.
* **Tài liệu:**
  * trang pháp lý một trang (Luật 91/2025/QH15, Nghị định 356/2025/NĐ-CP) và tên giấy phép dataset;
  * đồng bộ số test trong README, HUONG_DAN_TRIEN_KHAI và KIEM_THU_LAM_MO;
  * các tài liệu trong `docs/privacy/` vẫn còn số liệu v2.2;
  * sửa câu "không khôi phục được".
* **Đánh giá:** kết quả đủ 30 seed giữ kín và phần so sánh với v2.2 gốc.
