# Hướng phát triển

Ngày 19/12/2026 đóng băng tính năng. Việc nào không xong trước 17/12 thì ghi vào đây thay vì làm dở. Mỗi mục ghi lý do chưa làm và việc cần làm tiếp. Các mục đã nêu từ kế hoạch v2 (mục 2: RF-DETR, SAM online, OCR, NIR, robot, mở rộng Bắc/Nam, cảm biến phóng xạ, GPU cloud; RQ4–RQ6) vẫn giữ nguyên ở đó, không chép lại.

| Mục | Vì sao chưa làm | Việc cần làm | Nguồn |
|---|---|---|---|
| Lấy vị trí trên điện thoại (HTTPS) | Trình duyệt chỉ cấp vị trí trên HTTPS hoặc localhost. Demo chạy `http://IP-LAN` để không phải cài chứng chỉ trên điện thoại. Quyết định ngày 05/12 là không làm. | Cấp chứng chỉ cho máy demo (CA nội bộ, ví dụ mkcert, rồi cài CA lên điện thoại) hoặc dùng tên miền có HTTPS. Phần lấy vị trí không cần sửa. | ADR D11 |
| Gợi ý quốc gia từ nội dung ảnh (StreetCLIP/GeoCLIP, Việt Nam hay Nhật Bản) | Bị bỏ khỏi giai đoạn 2 theo yêu cầu ngày 05/12. | Phân loại zero-shot 2 lớp; chỉ hiện dạng gợi ý khi không có GPS và luôn hỏi xác nhận; chỉ bật nếu accuracy ≥ 0,8 trên ảnh test có ghi rõ quốc gia. | Kế hoạch 05/12, phần tùy chọn |
| Điện thoại đã ghép đôi tự đề xuất thành phố từ GPS trong ảnh | Thành phố của phiên ghép đôi do màn hình lớn chọn. | Gửi đề xuất từ điện thoại lên màn hình lớn và để người trình bày xác nhận. | ADR D11 |
| Thuộc tính vật liệu do model xuất (`is_packaging`, `is_clean`, loại giấy…) | Hiện hệ thống hỏi người dùng. | Gán nhãn thuộc tính và train đầu ra phụ. | ADR D8 |
| Điểm "hành vi xanh" (Green Points), bảng xếp hạng, đổi quà | Cần tài khoản người dùng, chống gian lận (một vật chụp nhiều lần) và đối tác đổi quà; không kịp trước 19/12. Ý tưởng học từ một dự án cùng đề tài (SmartDisposal), ngày 12/12. | Thêm tài khoản; mỗi lần bỏ đúng (ACCEPT hoặc CONFIRM đã trả lời) được điểm; chặn ảnh trùng bằng hash ảnh như bộ lọc dữ liệu; đo xem người dùng có quay lại không. | Ghi chú 12/12 |
| Quét mã QR/mã vạch trên bao bì để biết vật liệu | Cần cơ sở dữ liệu mã sản phẩm và vật liệu bao bì; Việt Nam chưa có nguồn mở đáng tin. | Bắt đầu bằng mã do nhóm tự gán cho các sản phẩm phổ biến; đọc mã bằng camera trên trình duyệt; ghép với Decision Engine như một nguồn vật liệu thay cho câu hỏi. | Ghi chú 12/12 |
| Trạm phân loại công cộng (camera + Jetson + nắp tự mở) | Cần phần cứng, thử độ trễ trên thiết bị nhúng và thử ngoài trời. | Xuất YOLO26n sang TensorRT; đo FPS và độ chính xác trên Jetson; nắp chỉ mở khi ACCEPT, các trạng thái khác báo người kiểm tra. | Ghi chú 12/12 |
| "Hành trình rác" chi tiết theo địa phương | Bản hiện tại (12/12) chỉ có một đoạn mô tả quy trình chung cho mỗi vật liệu, không có số liệu. | Ghi rõ rác Đà Nẵng đi về đâu (bãi chôn lấp, nhà máy đốt, cơ sở tái chế) khi có nguồn công khai của thành phố; thêm hình minh họa. | `configs/decision_engine_v1.yaml` (`journey_vi`) |
