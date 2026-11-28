# Cam kết không dùng SafeRoad AI để xử phạt cá nhân

SafeRoad AI là công cụ **phân tích an toàn hạ tầng giao thông**: tìm nút giao, làn
đường, khung giờ có nhiều xung đột suýt va chạm để đề xuất cải tạo (vạch sơn, đèn,
dải phân cách, biển báo). Hệ thống **không** phải công cụ giám sát hay xử phạt.

## Những việc hệ thống không làm, và biện pháp kỹ thuật bảo đảm

| Không làm | Biện pháp trong mã nguồn | Kiểm thử tự động |
|---|---|---|
| Đọc biển số (OCR / ALPR) | Không có thư viện OCR/ALPR trong mã nguồn | Quét toàn bộ `src/` tìm import `easyocr`, `pytesseract`, `paddleocr`, `fast_alpr`, `openalpr` → phải rỗng |
| Nhận dạng khuôn mặt | Không có thư viện nhận dạng mặt; Haar chỉ dùng để **che** và kiểm toán rò rỉ | Quét import `face_recognition`, `insightface`, `deepface` → phải rỗng |
| Lưu ảnh của từng xe/người | Bản ghi sự kiện chỉ gồm số liệu (TTC, PET, toạ độ mặt đất, loại phương tiện, mã track tạm thời) | `ConflictEvent` không có trường `plate`, `face`, `crop`, `image`, `person_id`... |
| Cho phép tra cứu một người/xe | Không có API tìm theo biển số, khuôn mặt, "vi phạm" | Không có route chứa `plate/face/identify/violation/fine/phat` |
| Cấp quyền xem video gốc | Quyền `video_raw`, `identify_person`, `plate_lookup`, `export_identity` không thuộc vai trò nào | Kiểm tra giao của mọi vai trò với tập quyền cấm = rỗng |

Mã track (`track_a`, `track_b`) chỉ có ý nghĩa trong một đoạn video, được cấp lại từ
đầu ở mỗi lần chạy, không liên kết được với danh tính.

## Cam kết của nhóm

1. Không cung cấp video, khung hình hay dữ liệu SafeRoad AI cho mục đích xác định,
   truy tìm hoặc xử phạt một cá nhân/phương tiện cụ thể.
2. Kết quả chỉ được báo cáo ở mức tổng hợp: theo vị trí, theo khung giờ, theo loại
   xung đột.
3. Mọi bổ sung chức năng nhận dạng (OCR biển số, nhận dạng mặt) đều trái với mục đích
   dự án và sẽ làm hỏng bộ kiểm thử `TestNoIndividualEnforcement`.
4. Dashboard hiển thị thường trực dòng "không dùng để xử phạt cá nhân".
