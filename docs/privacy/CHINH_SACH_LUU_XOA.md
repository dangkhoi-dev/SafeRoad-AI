# Chính sách lưu trữ và xoá dữ liệu – SafeRoad AI v2.2

*Áp dụng cho: mã nguồn SafeRoad AI, bản demo trực tuyến, máy nghiên cứu của nhóm.*
*Cấu hình thực thi: [`configs/retention.yaml`](../../configs/retention.yaml) · Lệnh: `saferoad purge`*

## 1. Mục đích và nguyên tắc

SafeRoad AI chỉ có **một** mục đích: thống kê xung đột giao thông (near-miss) để
tìm điểm nguy hiểm tại giao lộ. Mọi dữ liệu được thu, giữ và xoá theo mục đích đó.

| Nguyên tắc | Cách thực hiện trong hệ thống |
|---|---|
| **Tối thiểu hoá** | Không lưu ảnh cắt của xe/người, không nhận dạng biển số (OCR), không nhận dạng khuôn mặt. Kết quả lưu là số liệu (TTC, PET, toạ độ mặt đất, loại phương tiện). |
| **Ẩn danh trước khi lưu** | Mọi video ghi ra đĩa đều qua bộ ẩn danh fail-safe. Pipeline tự bật ẩn danh khi có ghi video. Cờ `allow_unblurred_output` chỉ có hiệu lực với dữ liệu phát lại từ bộ mô phỏng; với video thật luôn bị bỏ qua. |
| **Giới hạn thời gian** | Mỗi loại dữ liệu có thời hạn cố định (mục 2). Hết hạn là xoá tự động. |
| **Truy vết được** | Mỗi lần xoá ghi một dòng vào `data/outputs/privacy_audit.jsonl` (thời điểm, quy tắc, đường dẫn, tuổi file). Nhật ký không chứa nội dung dữ liệu. |

## 2. Thời hạn lưu theo loại dữ liệu

| Loại dữ liệu | Có thông tin nhận dạng? | Nơi lưu | Thời hạn tối đa | Cơ chế xoá |
|---|---|---|---|---|
| Video người dùng tải lên bản demo | **Có** (chưa che) | Thư mục tạm của máy chủ | **Xoá ngay khi xử lý xong**, kể cả khi lỗi | `JobManager` tự xoá; `purge` dọn phần sót sau **1 giờ** |
| Overlay trung gian của job (`overlay_raw.mp4`) | Đã che | `data/jobs/<id>/` | Xoá ngay sau khi chuyển mã | `JobManager` tự xoá |
| Kết quả job demo (video đã che, `results.json`) | Đã che | `data/jobs/<id>/` | **24 giờ** | `JobManager.purge_expired()` mỗi lần có job mới + `purge` |
| Video tự quay chưa che (nghiên cứu) | **Có** | `data/raw/capture/` trên máy nghiên cứu, ổ mã hoá | **7 ngày** – trong thời gian này phải ẩn danh xong rồi xoá bản gốc | `purge` (đặt lịch hằng ngày) |
| Video đã che (minh hoạ, rà soát nhãn) | Đã che | `data/outputs/**/overlay*.mp4`, `*_anon*.mp4` | **30 ngày** | `purge` |
| Sự kiện xung đột (SQLite `saferoad.db`) | Không (số liệu, không có ảnh) | `data/outputs/` | **365 ngày** (đủ cho thống kê theo mùa) | `purge` xoá phiên cũ hơn hạn |
| Số liệu tổng hợp (heatmap, điểm đen) | Không | `results.json`, báo cáo | Không giới hạn | – |
| Nhật ký truy cập & nhật ký xoá | Tên người dùng nội bộ, IP | `data/outputs/*.jsonl` | **180 ngày** (lưu trữ cũ ở `archive_logs/`) | `purge` |
| Bộ dữ liệu công khai (Kaggle, MVTI) | Theo giấy phép gốc | `data/raw/` | Theo giấy phép, xem `docs/dataset_license.md` | Thủ công |

Ngoại lệ được ghi rõ trong `exempt` của `configs/retention.yaml` (vd. video minh hoạ
`docs/assets/privacy_demo.mp4`, vốn là cảnh mô phỏng, không có người thật).

## 3. Vận hành

```bash
saferoad purge --dry-run         # xem trước những gì sẽ bị xoá
saferoad purge                   # xoá thật + ghi nhật ký
```

* **Đặt lịch hằng ngày.** Linux: `0 3 * * * cd /srv/saferoad && saferoad purge`.
  Windows: Task Scheduler chạy `saferoad purge` lúc 03:00.
* Quản trị viên dashboard có thể chạy từ xa: `POST /api/admin/purge?dry_run=false`
  (cần vai trò `admin`, có ghi nhật ký).
* Lệnh xoá chỉ hoạt động bên trong thư mục gốc dự án. Đường dẫn là symlink hoặc
  trỏ ra ngoài thư mục gốc bị bỏ qua và báo lại (`skipped_unsafe`).

## 4. Quy trình với video tự quay (video thật)

1. Quay → chép vào `data/raw/capture/` trên **máy nghiên cứu** (ổ mã hoá BitLocker/LUKS). Không chép lên dịch vụ đám mây công cộng.
2. Trong vòng 7 ngày: `saferoad anonymize --source <video> --out data/outputs/<tên>_anon.mp4 --secondary haar --audit`.
3. Người thứ hai xem lại các frame mà kiểm toán Haar gắn cờ, cùng các frame che kín (`fallback_reasons` trong file dấu). Có lộ thì hiệu chỉnh theo camera (`pad_px`, `plate_band`) hoặc thêm vùng cố định (`privacy.zones`) cho chỗ đỗ xe, vỉa hè, rồi chạy lại (xem `KIEM_THU_LAM_MO.md`, mục 8).
4. Xoá bản gốc. Từ đây chỉ dùng bản `_anon.mp4` có file dấu `.privacy.json`.
5. Dashboard chỉ phát video có dấu ẩn danh khớp SHA-256 (mục kiểm soát truy cập).

## 5. Yêu cầu xoá từ người dân

Nếu một người nhận ra mình hoặc xe của mình trong video đã công bố, nhóm xoá đoạn
video đó trong vòng **72 giờ** kể từ khi nhận yêu cầu, và ghi vào nhật ký xoá. Số
liệu tổng hợp không chứa thông tin nhận dạng nên không cần xoá.

## 6. Không dùng để xử phạt cá nhân

Dữ liệu SafeRoad AI **không được dùng** để xác định, truy tìm hay xử phạt một người
hay một phương tiện cụ thể. Chi tiết và các biện pháp kỹ thuật đi kèm:
[`CAM_KET_KHONG_XU_PHAT.md`](CAM_KET_KHONG_XU_PHAT.md).
