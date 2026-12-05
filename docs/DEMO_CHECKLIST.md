# Kịch bản demo (cập nhật 05/12/2026, 15:37)

Đang có hai server:

- **Cổng 8000** cho luồng chính: có Grounding DINO (khung nét đứt cho đồ cồng kềnh) và ghép đôi điện thoại.
- **Cổng 8001** chỉ cho phần **góp ý nhãn**. Đây là bản xem trước của Codex; ở cổng này Grounding DINO không chạy vì GPU hết bộ nhớ, nên không có khung đồ cồng kềnh.

## Chuẩn bị (2 phút trước khi bắt đầu)

1. Mở 3 tab trên laptop:
   - **Tab A**: `http://localhost:8000/#/classify` để thao tác chính;
   - **Tab B**: `http://localhost:8000/#/display` để chiếu lên màn hình lớn và hiện mã QR;
   - **Tab C**: `http://localhost:8001/#/classify` cho phần góp ý nhãn.
2. Mở thêm một terminal ở thư mục dự án cho phần show dữ liệu.
3. Ở Tab A, chạy thử một ảnh mẫu bất kỳ. Ảnh đầu tiên có thể mất khoảng 4 giây.
4. Điện thoại vào cùng Wi-Fi với laptop.
5. Ảnh cần dùng nằm ở `data/demo_photos/`.

## Các bước (khoảng 12 phút)

| Bước | Tab | Thao tác | Kết quả mong đợi | Câu nói gợi ý |
|---|---|---|---|---|
| 1. Mở đầu (30 giây) | A | Trang Phân loại | | "Người dân chụp rác; hệ thống khoanh từng vật và chỉ thùng theo quy định của thành phố. Không chắc thì hỏi lại, không đoán." |
| 2. Rác nhỏ (2 phút) | A | **Tắt** công tắc "Tìm cả đồ cồng kềnh". Ảnh mẫu "Chai nhựa rõ nét" | 1 vật, thùng **Tái chế** | "YOLO khoanh vật, tầng quyết định chỉ thùng theo Luật Bảo vệ môi trường 2020." |
| | A | Ảnh mẫu "Cốc dùng một lần", rồi trả lời câu hỏi | Hệ thống hỏi vật liệu, trả lời xong mới ra thùng | "Cốc có thể bằng giấy hay nhựa, camera không chắc nên hỏi người dùng." |
| | A | Ảnh mẫu "Chai nhựa, ảnh bị mờ" | Cảnh báo ảnh mờ, chuyển người kiểm tra | "Ảnh xấu thì không kết luận." |
| 3. An toàn (1 phút) | A | Ảnh mẫu "Pin AA lắp trong thiết bị" | Cảnh báo pin; mọi vật thành **Nguy hại** | "Nhánh nhận diện pin ghi đè mọi quyết định thùng thường." |
| | A | Bấm nút "Tôi nghi đây là rác y tế" | Hiện hướng dẫn phòng ngừa | "Camera không xác nhận được rác y tế, nên người dùng tự báo." |
| 4. Không bịa (30 giây) | A | Ảnh mẫu "Bãi cỏ, không có rác" | "Không nhận ra vật nào" | "Không có rác thì không vẽ ra vật." |
| 5. Đồ cồng kềnh (2 phút) | A | **Bật** công tắc. Bấm Chọn ảnh, chọn `1_do_cong_kenh.jpg` | 10 khung **nét đứt** (xe đạp, tủ, chăn nệm…), mỗi vật hỏi "Có phải … không?" | "Model chính chỉ biết 9 nhóm rác nhỏ. Grounding DINO tìm thêm đồ cồng kềnh, nhưng chỉ là **gợi ý**, vì nó nhận ra đồ vật chứ không biết đồ đó có phải rác. Quán cà phê sạch cũng có bàn ghế, nên mọi gợi ý phải được xác nhận, và có công tắc để tắt." |
| 6. Theo thành phố (2 phút) | A | Ô thành phố chọn **Nagasaki**, bấm **Đúng** ở "Chăn, nệm" | **Rác cồng kềnh (粗大ごみ)**: đăng ký trước, có phí | "Đổi thành phố chỉ chạy lại tầng luật, mất 0,04 giây, không chạy lại model." |
| | A | Chọn ảnh `3_gps_hoian_quangnam_cu.jpg` | Tự về **Đà Nẵng**, kèm ghi chú Quảng Nam cũ | "GPS trong ảnh được đọc ngay trên máy; chỉ giữ tên thành phố, không lưu tọa độ." |
| | A | Chọn ảnh `4_gps_hanoi_ngoai_vung.jpg` | "Chưa có bộ quy định cho khu vực này" | "Ngoài vùng hỗ trợ thì không đoán." |
| 7. Điện thoại (1,5 phút) | B | Dùng điện thoại quét QR, rồi chụp rác thật | Kết quả hiện trên cả điện thoại và màn hình lớn | "Ảnh chỉ nằm trong RAM, không lưu nếu người dùng không đồng ý." |
| 8. Góp ý nhãn (1,5 phút) | C | Ảnh mẫu "Hai chai nhựa trên bãi biển": bấm **Góp ý nhãn** ở một vật để sửa nhãn; bấm **Báo vật bỏ sót** rồi kéo khoanh vật; đánh dấu đồng ý; bấm Gửi | "Góp ý đã vào hàng đợi duyệt" | "Người dùng giúp sửa model. Góp ý vào hàng đợi duyệt, không bao giờ vào tập test; góp ý trên ảnh mẫu không dùng để train." |
| 9. Dữ liệu (1 phút) | terminal | Chạy `backend/.venv-linux/bin/python scripts/show_db.py` | Bảng SQLite và hàng đợi góp ý | "6 dòng trên bản đồ là **dữ liệu mẫu**, đã đánh dấu. Dữ liệu thật là các góp ý trong hàng đợi. Hệ thống không lưu tọa độ, phiên làm việc nằm trong RAM." |
| 10. Kết (30 giây) | | | | Nêu số liệu thật và hướng tiếp theo (mục dưới) |

## Trả lời trung thực khi được hỏi

- **Độ chính xác:**
  - Trên test gốc, mAP50 là **0,225** (CI95 0,19–0,32), nhưng tập này chỉ có 11 ảnh nên chưa phải số chính thức.
  - Chưa có ảnh chụp ở Đà Nẵng. Tập `vn_selfshot_test` sẽ đo mức tụt khi chạy trên ảnh thực tế ở Việt Nam.
- **Grounding DINO:** chưa được đánh giá. Đã có công cụ đo, đang chờ nhóm gán nhãn ảnh.
- **Nhánh pin:** là thử nghiệm. Điểm thấp không có nghĩa là an toàn.
- **Khẩu trang và rác y tế:** là giới hạn đã biết; người dùng tự báo bằng nút "Tôi nghi đây là rác y tế".
- **Train lại:** chỉ làm khi được duyệt. Model mới phải tốt hơn trên ảnh Việt Nam mà không tụt trên test gốc.
- **Quyền riêng tư:** xóa EXIF và GPS khỏi ảnh, không lưu tọa độ, chỉ lưu ảnh khi người dùng đồng ý.

## Sự cố

| Sự cố | Cách xử lý |
|---|---|
| Không có khung nét đứt ở bước 5 | Kiểm tra mình đang ở **Tab A (8000)**, không phải 8001, và công tắc đang bật |
| Điện thoại không vào được | Kiểm tra chung Wi-Fi hoặc dùng hotspot laptop; chạy `sudo ufw allow 8000/tcp`; hoặc dùng nút **Tải ảnh từ máy này** trên Tab B |
| Model treo | Dừng server 8000 và chạy lại `WASTE_ACCESS_CODE=<mã> scripts/run_demo.sh`, rồi chạy thử một ảnh trước khi demo tiếp |
| Đổi thành phố thì báo kết quả hết hạn | Chọn lại ảnh |
| Trang trắng | Ctrl+Shift+R |
