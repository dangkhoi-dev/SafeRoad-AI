# Kiểm soát quyền truy cập video – SafeRoad AI v2.2

*Mã nguồn: [`src/saferoad/dashboard/access.py`](../../src/saferoad/dashboard/access.py),
[`server.py`](../../src/saferoad/dashboard/server.py) · Kiểm thử: `tests/test_retention_access.py`*

## 1. Nguyên tắc

1. **Không ai xem được video gốc chưa che qua hệ thống, kể cả quản trị viên.**
   Quyền `video_raw` không tồn tại trong bảng quyền. Video gốc chỉ nằm trên máy
   nghiên cứu (xem chính sách lưu/xoá).
2. **Quyền tối thiểu.** Khách chỉ thấy số liệu. Muốn xem video (đã che) phải có
   tài khoản được cấp.
3. **Mọi lần xem video đều để lại dấu vết** (ai, khi nào, file nào, từ IP nào).
4. **Không có chức năng tra cứu cá nhân.** Không có API tìm theo biển số, khuôn
   mặt hay "vi phạm"; kiểm thử tự động khẳng định điều này.

## 2. Vai trò và quyền

| Quyền \ Vai trò | public (khách) | viewer | reviewer | admin |
|---|:-:|:-:|:-:|:-:|
| Số liệu tổng hợp, bản đồ rủi ro, đánh giá (`aggregate`) | ✓ | ✓ | ✓ | ✓ |
| Danh sách sự kiện TTC/PET, không có ảnh (`events`) | ✓ | ✓ | ✓ | ✓ |
| Xem video **đã che** (`video_anonymized`) | – | ✓ | ✓ | ✓ |
| Màn hình rà soát nhãn, ghi nhãn (`review`) | – | – | ✓ | ✓ |
| Đọc nhật ký truy cập/xoá (`audit`) | – | – | – | ✓ |
| Chạy dọn dữ liệu quá hạn (`purge`) | – | – | – | ✓ |
| Xem video gốc, nhận dạng người/biển số, xuất danh tính | ✗ | ✗ | ✗ | ✗ |

Ngoại lệ có chủ đích:

* Trên bản demo, người vừa tải video lên xem được **video đã che của chính job đó**
  bằng mã job (10 ký tự ngẫu nhiên, chỉ người tải biết). Video tự xoá sau 24 giờ.
* **Video mô phỏng** (không có người/xe thật, ví dụ `docs/assets/demo_overlay.mp4`,
  `privacy_demo_compare.mp4`) có dấu `"synthetic": true` hợp lệ thì khách cũng xem được.
  Dấu này chỉ được ghi khi nguồn là dữ liệu phát lại từ bộ mô phỏng (`ReplayDetector`).
  Với video thật, cờ `allow_unblurred_output` bị bỏ qua và video luôn bị ép ẩn danh.

## 3. Cơ chế kỹ thuật

| Thành phần | Thực hiện |
|---|---|
| Danh tính | Token ngẫu nhiên 32 byte (`secrets.token_urlsafe`). File người dùng chỉ lưu **SHA-256** của token (mất file không lộ token); so sánh bằng `hmac.compare_digest`. File được đặt quyền `600`. |
| Truyền token | Header `Authorization: Bearer <token>` (API, script) hoặc cookie `HttpOnly; SameSite=Strict` (+`Secure` khi chạy HTTPS) sau khi đăng nhập ở thanh bên dashboard. Cookie hết hạn sau 8 giờ. |
| Kiểm tra quyền | Mỗi endpoint khai báo quyền cần có qua `Depends(need("<quyền>"))`. Token sai → 401; thiếu quyền → 403. Cả hai đều ghi nhật ký `deny`. |
| Chỉ phát video đã che | Bước ẩn danh ghi file dấu `<video>.privacy.json` chứa cấu hình che và **SHA-256 của chính file video**. Dashboard chỉ phát khi dấu tồn tại và băm khớp; tráo file khác vào cùng tên thì bị từ chối (403). Màn hình rà soát tự tìm bản `<tên>_anon.mp4` cạnh video gốc; không có thì không phát và không lộ đường dẫn file gốc ra trình duyệt. |
| Thời điểm ghi dấu (v2.2) | Video được ghi vào file tạm `<tên>.part.mp4`; dấu cũ bị xoá **trước** khi bắt đầu. Chỉ khi ghi xong toàn bộ mới đổi tên thành file thật, tính SHA-256 trên file cuối cùng rồi mới ghi dấu. Hỏng giữa chừng (detector treo, lỗi vẽ, Ctrl+C) thì xoá file tạm, **không** có dấu, nên không phát được. Pipeline cũng chỉ ghi dấu sau khi chạy xong, không ghi trong `finally`. |
| Mọi đường phát đều kiểm cùng một hàm | `/api/video` (kể cả video của job) và `/api/review/{tên}/video` gọi `is_servable()`. Trang tĩnh (`scripts/build_static_site.mjs`) kiểm dấu và SHA-256 trước khi chép video; thiếu dấu thì không chép. |
| Nhật ký | `data/outputs/access_audit.jsonl`, mỗi dòng: `time, user, role, action, resource, result, ip`. Không ghi token. Admin đọc qua `GET /api/admin/audit`. |
| Khách | Mặc định vai trò `public`; biến `SAFEROAD_ANON_ROLE` chỉ chấp nhận `public`/`viewer`/`reviewer` – cấu hình khách thành `admin` sẽ báo lỗi khi khởi động. |

## 4. Vận hành

```bash
# Cấp quyền (token hiện MỘT lần – gửi riêng cho người dùng qua kênh an toàn)
saferoad access add --user khoi --role reviewer
saferoad access add --user hung --role reviewer
saferoad access add --user giamkhao --role viewer
saferoad access list
saferoad access revoke --user giamkhao        # có hiệu lực ngay ở request kế tiếp

# Chạy dashboard
SAFEROAD_ACCESS_FILE=configs/access_users.json saferoad serve
```

* File người dùng mặc định `configs/access_users.json`. **Không commit file này**
  (thêm `configs/access_users.json` và `data/outputs/*.jsonl` vào `.gitignore`).
* Dashboard tự nạp lại file người dùng khi file thay đổi, nên cấp/thu hồi có hiệu
  lực ngay mà không cần khởi động lại.
* Bản demo công khai (Modal/HF Space): chạy sau HTTPS; không cấp tài khoản `admin`
  trên máy chủ công khai.

## 5. Ma trận kiểm thử (tự động, `tests/test_retention_access.py`)

| Ca | Kỳ vọng | Kết quả |
|---|---|---|
| Khách gọi `/api/video`, `/api/review` | 401 | Đạt |
| Token sai | 401 + nhật ký `deny` | Đạt |
| viewer xem video đã che / mở rà soát / chạy purge | 200 / 403 / 403 | Đạt |
| admin mở video gốc chưa che trong danh sách rà soát | 403, không lộ đường dẫn | Đạt |
| reviewer, có bản `_anon.mp4` có dấu | 200 | Đạt |
| Tráo nội dung file video sau khi đã ghi dấu | Từ chối | Đạt |
| Khách xem video mô phỏng có dấu "synthetic" hợp lệ | 200 | Đạt |
| Ẩn danh bị ngắt giữa chừng / pipeline hỏng giữa chừng | Không có file, không có dấu | Đạt |
| Cờ `allow_unblurred_output` với detector thật | Bị bỏ qua, video vẫn bị che | Đạt |
| Đăng nhập bằng cookie, đăng xuất | Cookie HttpOnly, về `public` | Đạt |
| Token chỉ lưu dạng băm, thu hồi có hiệu lực | Đạt | Đạt |
| Không vai trò nào có quyền nhận dạng; không có API `plate/face/identify/violation` | Đạt | Đạt |
