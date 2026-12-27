# Waste AI Đà Nẵng

Ứng dụng web chụp ảnh để biết rác bỏ thùng nào theo quy định ở Đà Nẵng, và gửi ảnh kèm vị trí để báo điểm rác. Đây là đồ án chuyên ngành của nhóm tôi tại Trường Đại học Công nghệ Thông tin và Truyền thông Việt – Hàn.

![Kết quả phân loại: ứng dụng khoanh từng vật và hỏi lại khi chưa chắc](docs/report/figures/ss_d_classify_result.jpg)

## Dự án này làm gì

Luật Bảo vệ môi trường 2020 chia rác sinh hoạt thành ba nhóm và yêu cầu phân loại tại nguồn. Nhưng cầm một cốc giấy dính trà sữa hay một viên pin trên tay, nhiều người không chắc phải bỏ vào đâu. Ở Đà Nẵng, rác còn nằm ngoài đường và bờ biển, người thấy cũng thường không biết báo cho ai.

Nhóm tôi làm một ứng dụng cho cả hai việc:

- **Phân loại:** khoanh từng vật trong ảnh rồi chỉ thùng. Chưa chắc thì ứng dụng hỏi lại, không đoán.
- **Cảnh báo pin:** pin có bộ lọc riêng và luôn được hướng dẫn giữ riêng.
- **Báo điểm rác:** gửi ảnh, vị trí và mô tả; đơn vị xử lý xem và cập nhật trạng thái trên trang riêng.
- **Đổi theo thành phố:** có sẵn quy định của Đà Nẵng, Nagasaki và Yokkaichi.

| Bỏ được ngay | Nghi là pin | Báo điểm rác |
|---|---|---|
| ![Chai nhựa được chỉ vào thùng tái chế](docs/report/figures/ss_m_classify_mid.png) | ![Cảnh báo pin, giữ riêng](docs/report/figures/ss_m_battery_mid.png) | ![Biểu mẫu báo điểm rác có bản đồ](docs/report/figures/ss_m_report_form.png) |

## Cách dùng

1. Chạy máy chủ trên laptop (xem [Chạy trên máy](#chạy-trên-máy)), mở trang **Màn hình lớn** rồi dùng điện thoại quét mã QR.
2. Chọn thành phố, bấm **Chụp ảnh** hoặc **Chọn ảnh**. Đưa vật lại gần thì kết quả tốt hơn.
3. Xem thẻ của từng vật. Thẻ vàng cần bạn trả lời một câu hỏi, ví dụ vật có dính thức ăn không. Thẻ đỏ là rác nguy hại, phải giữ riêng.
4. Camera không nhận ra thì tra theo tên vật.
5. Rác nằm ngoài đường thì bấm **Báo điểm rác này**, chọn vị trí rồi gửi.

Ảnh phân loại không được lưu. Ảnh và tọa độ chỉ được lưu khi bạn bấm gửi phản ánh, và sẽ hiện công khai trên bản đồ của ứng dụng.

## Công nghệ nào làm việc gì

| Công nghệ | Dùng để | Xem trong mã |
|---|---|---|
| YOLO26n (PyTorch, Ultralytics) | Khoanh từng vật theo chín nhóm rác | `backend/app/yolo_detector.py`, `scripts/train_yolo_pilot.py` |
| YOLO26n-cls | Lọc riêng xem có phải pin không | `backend/app/battery_screen.py` |
| Grounding DINO | Gợi ý đồ cồng kềnh ngoài chín nhóm, luôn hỏi người dùng xác nhận | `backend/app/open_vocab.py` |
| Decision Engine (Python) | Quyết định chỉ thùng, hỏi thêm, đề nghị chụp lại hay cảnh báo | `backend/app/decision_engine.py` |
| YAML, JSON | Quy định từng thành phố, tách khỏi mô hình | `configs/`, `backend/app/city_rules.py` |
| FastAPI | API nhận ảnh, phục vụ luôn giao diện web | `backend/app/main.py` |
| SQLite | Lưu phản ánh điểm rác | `backend/app/database.py` |
| React, Vite | Giao diện web, ưu tiên điện thoại | `frontend/src/demo/` |
| Leaflet, OpenStreetMap | Bản đồ điểm rác, chọn vị trí | `frontend/src/demo/MapPage.jsx` |

![Kiến trúc tổng thể hệ thống](docs/report/figures/h6_kien_truc.png)

## Mô hình tốt đến đâu

Nhóm huấn luyện detector chín lần và chấm trên các tập kiểm thử đã khóa bằng mã băm. Bản đầu tiên (v1.0) vẫn được chọn để demo:

| Phép đo của v1.0 | Kết quả |
|---|---|
| Ảnh demo nhận đúng nhóm | 11/12 |
| 182 vật chụp gần | 98 đúng thùng, 0 sai thùng, 56 đề nghị chụp lại, 28 bỏ sót |
| Rác nhỏ ở lề đường | chỉ tìm thấy khoảng 19% số vật |
| Tốc độ trên CPU | khoảng 23 ms mỗi ảnh |
| Bộ lọc pin (tập kiểm thử phát triển, 760 ảnh) | precision 0,998, recall 0,981 |

Những điều số liệu này **chưa** chứng minh được:

- Chưa có ảnh nào trong tập kiểm thử chụp tại Đà Nẵng. Tập chụp gần chỉ có chai và lon.
- 12 ảnh demo là mẫu rất nhỏ, nên chênh lệch giữa các bản phần lớn chưa có ý nghĩa thống kê.
- Kết quả "không phải pin" không có nghĩa là vật an toàn.
- Phản ánh chưa tự gửi sang hệ thống của thành phố.

Cách đo và bảng so sánh đầy đủ nằm ở chương 3 của [báo cáo đồ án](docs/report/BAO_CAO_DO_AN.md).

## Chạy trên máy

Cần Python 3.14 và Node 24, đã kiểm trên Ubuntu. Cài đặt từng bước ở [docs/ONBOARDING.md](docs/ONBOARDING.md), sau đó:

```bash
scripts/run_demo.sh
```

Lệnh này build giao diện, chạy máy chủ ở cổng 8000 và in mã truy cập. Mở `http://localhost:8000/#/display` để hiện mã QR.

**Trọng số mô hình và dữ liệu không có trong repo.** Clone về thì xem được mã và chạy được phần lớn kiểm thử, nhưng muốn nhận diện ảnh phải xin gói trọng số từ tôi.

## Nhóm thực hiện

| Thành viên | Vai trò | Việc chính |
|---|---|---|
| **Huy** | Team Leader | Điều phối, review, tích hợp mô hình với backend và frontend |
| **Bảo** | AI Model & Dataset | Chuẩn bị dữ liệu, huấn luyện và đánh giá mô hình |
| **Minh** | Backend, Frontend & Integration | API FastAPI, giao diện React, kiểm thử toàn luồng |

## Tài liệu

- [Báo cáo đồ án](docs/report/BAO_CAO_DO_AN.md): bản mô tả đầy đủ và mới nhất.
- [Quyết định thiết kế](docs/DECISIONS.md): vì sao chọn từng hướng, gồm cả lúc đổi ý.
- [API](docs/API_CONTRACT.md), [nhật ký huấn luyện](docs/TRAINING_LOG.md), [kịch bản demo](docs/DEMO_CHECKLIST.md), [hướng phát triển](docs/HUONG_PHAT_TRIEN.md).
- [Bản MobileNet cũ](docs/archive/mobilenet-v0/README.md): mô hình đầu tiên, giữ để xem lại lịch sử.

Nguồn và giấy phép ảnh mẫu: [demo_set/ATTRIBUTION.md](demo_set/ATTRIBUTION.md).
