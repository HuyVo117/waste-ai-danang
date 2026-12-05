# Hướng phát triển

Ngày 19/12/2026 đóng băng tính năng. Việc nào không xong trước 17/12 thì ghi vào đây thay vì làm dở. Mỗi mục ghi lý do chưa làm và việc cần làm tiếp. Các mục đã nêu từ kế hoạch v2 (mục 2: RF-DETR, SAM online, OCR, NIR, robot, mở rộng Bắc/Nam, cảm biến phóng xạ, GPU cloud; RQ4–RQ6) vẫn giữ nguyên ở đó, không chép lại.

| Mục | Vì sao chưa làm | Việc cần làm | Nguồn |
|---|---|---|---|
| Lấy vị trí trên điện thoại (HTTPS) | Trình duyệt chỉ cấp vị trí trên HTTPS hoặc localhost. Demo chạy `http://IP-LAN` để không phải cài chứng chỉ trên điện thoại. Quyết định ngày 05/12 là không làm. | Cấp chứng chỉ cho máy demo (CA nội bộ, ví dụ mkcert, rồi cài CA lên điện thoại) hoặc dùng tên miền có HTTPS. Phần lấy vị trí không cần sửa. | ADR D11 |
| Gợi ý quốc gia từ nội dung ảnh (StreetCLIP/GeoCLIP, Việt Nam hay Nhật Bản) | Bị bỏ khỏi giai đoạn 2 theo yêu cầu ngày 05/12. | Phân loại zero-shot 2 lớp; chỉ hiện dạng gợi ý khi không có GPS và luôn hỏi xác nhận; chỉ bật nếu accuracy ≥ 0,8 trên ảnh test có ghi rõ quốc gia. | Kế hoạch 05/12, phần tùy chọn |
| Điện thoại đã ghép đôi tự đề xuất thành phố từ GPS trong ảnh | Thành phố của phiên ghép đôi do màn hình lớn chọn. | Gửi đề xuất từ điện thoại lên màn hình lớn và để người trình bày xác nhận. | ADR D11 |
| Thuộc tính vật liệu do model xuất (`is_packaging`, `is_clean`, loại giấy…) | Hiện hệ thống hỏi người dùng. | Gán nhãn thuộc tính và train đầu ra phụ. | ADR D8 |
