# Tờ hướng dẫn demo (bản 05/12/2026)

Hệ thống đã được diễn tập trên Chrome ngày 05/12. Kết quả: 10 ảnh mẫu, 7 trang, điện thoại vào qua IP LAN; không có lỗi JavaScript hay lỗi API.

## Trước demo 15 phút

1. **Cắm sạc laptop** để GPU chạy đủ tốc độ, và đóng các ứng dụng đang dùng GPU. Server dùng khoảng 2,6 GB VRAM.
2. **Server.**
   - Nếu chưa chạy:
     ```bash
     cd ~/Projects/ai-waste-classification && WASTE_ACCESS_CODE=<mã> scripts/run_demo.sh
     ```
   - Kiểm tra `http://localhost:8000/api/health` trả 200.
   - **Chạy thử một ảnh trước khi khán giả xem.** Ảnh đầu tiên mất khoảng 4 giây vì phải nạp model; các ảnh sau mất khoảng 0,5 giây.
3. **Mạng.**
   - Điện thoại và laptop dùng chung Wi-Fi, hoặc điện thoại bắt hotspot của laptop (không cần Internet).
   - Đổi mạng thì IP đổi: mở lại trang **Màn hình lớn** hoặc bấm **Phiên mới** để mã QR lấy IP mới.
   - Nếu điện thoại không mở được trang: `sudo ufw allow 8000/tcp`.
4. **Hai tab trên laptop:**
   - `http://localhost:8000/#/display` để chiếu lên màn hình lớn;
   - `http://localhost:8000/#/classify` để thao tác.
5. Ảnh dùng cho demo nằm ở `data/demo_photos/`:
   - `1_do_cong_kenh.jpg`
   - `2_gps_nagasaki.jpg`
   - `3_gps_hoian_quangnam_cu.jpg`
   - `4_gps_hanoi_ngoai_vung.jpg`
   - `5_gps_danang.jpg`

## Kịch bản (khoảng 10 phút)

**Công tắc "Tìm cả đồ cồng kềnh, đồ điện"** nằm dưới hai nút chụp. **Tắt** nó khi demo rác nhỏ và ảnh sạch. **Bật** nó khi demo đồ cồng kềnh. Đổi công tắc thì ảnh đang xem được phân tích lại.

| # | Thao tác | Kết quả mong đợi | Ý cần nói |
|---:|---|---|---|
| 1 | Công tắc **tắt**. Ảnh mẫu "Chai nhựa rõ nét" | 1 vật, chỉ thẳng thùng Tái chế | Detector YOLO khoanh vật, tầng quyết định chỉ thùng |
| 2 | "Cốc dùng một lần" | Hỏi lại vật liệu, bấm trả lời là ra thùng | Không chắc thì hỏi lại, không đoán |
| 3 | "Pin AA lắp trong thiết bị" | Cảnh báo pin, mọi vật thành **nguy hại** | Nhánh pin ghi đè quyết định thùng thường |
| 4 | "Bãi cỏ, không có rác" | "Không nhận ra vật nào" | Không bịa ra vật |
| 5 | "Cùng chai nhựa, ảnh bị mờ" | Cảnh báo ảnh mờ, chuyển sang người kiểm tra | Kiểm chất lượng ảnh trước khi kết luận |
| 6 | Công tắc **bật**. Bấm **Chọn ảnh**, chọn `1_do_cong_kenh.jpg` | 10 khung nét đứt (xe đạp, nội thất, chăn nệm…), mỗi vật hỏi "Có phải … không?" | Grounding DINO tìm đồ ngoài 9 nhóm, nhưng chỉ gợi ý |
| 7 | Ô thành phố chọn **Nagasaki**, rồi bấm **Đúng** ở "Chăn, nệm, gối" | "Rác cồng kềnh (粗大ごみ)", ghi "đăng ký trước, có phí" | Đổi thành phố chỉ chạy lại tầng luật (0,04 giây), không chạy lại model |
| 8 | Chọn ảnh `2_gps_nagasaki.jpg` | Thành phố tự chuyển sang Nagasaki, nhãn ghi "Theo vị trí trong ảnh" | GPS được đọc ngay trên máy, chỉ giữ tên thành phố |
| 9 | Chọn ảnh `3_gps_hoian_quangnam_cu.jpg` | Đà Nẵng, kèm ghi chú về Quảng Nam cũ | Đà Nẵng tính theo địa giới sau sáp nhập |
| 10 | Chọn ảnh `4_gps_hanoi_ngoai_vung.jpg` | "Chưa có bộ quy định cho khu vực này", con trỏ nhảy về ô chọn | Ngoài vùng hỗ trợ thì không đoán |
| 11 | Trên **Màn hình lớn**, dùng điện thoại quét QR rồi chụp rác thật | Kết quả hiện trên cả điện thoại và màn hình lớn | Ảnh chỉ nằm trong RAM; chỉ lưu khi người dùng đồng ý |
| 12 | (nếu còn thời gian) các trang Lịch sử, Thu gom và nguy hại, Đánh giá, Về model | | |

Muốn demo nút "Dùng vị trí của tôi" thì làm trên laptop: Chrome DevTools > Sensors > Location. Điện thoại không lấy được vị trí qua `http://`, nên trên điện thoại phải chọn thành phố bằng tay.

## Nói thật về giới hạn khi được hỏi

- Detector chỉ có 9 nhóm rác nhỏ. Trên test gốc, mAP50 là 0,225 (CI95 0,19–0,32), nhưng tập này chỉ có 11 ảnh nên đây không phải số chính thức. **Chưa có ảnh chụp ở Đà Nẵng**; tập `vn_selfshot_test` đang chờ ảnh.
- Grounding DINO **chưa được đánh giá**. Nó nhận ra đồ vật nhưng không biết đồ đó có phải rác hay không (quán cà phê sạch cũng có bàn ghế), nên mọi gợi ý đều phải được xác nhận, và có công tắc để tắt.
- Nhánh pin là thử nghiệm: điểm thấp không có nghĩa là an toàn. Khẩu trang và rác y tế là giới hạn đã biết; có nút "Tôi nghi đây là rác y tế".
- Vị trí được xử lý trên máy, không lưu tọa độ.

## Sự cố và cách xử lý

| Sự cố | Cách xử lý |
|---|---|
| Model lỗi hoặc treo | Dừng server (Ctrl+C) và chạy lại. Nếu vẫn lỗi: `WASTE_DEMO_REPLAY=1 WASTE_ACCESS_CODE=<mã> scripts/run_demo.sh`. Ảnh mẫu khi đó dùng kết quả lưu sẵn, không có gợi ý đồ cồng kềnh. |
| Chậm, hoặc GPU hết bộ nhớ | `WASTE_OPEN_VOCAB=0 WASTE_ACCESS_CODE=<mã> scripts/run_demo.sh` tắt hẳn Grounding DINO |
| Điện thoại không vào được | Kiểm tra chung Wi-Fi hoặc dùng hotspot laptop; chạy `sudo ufw allow 8000/tcp`. Cách thay thế: nút **Tải ảnh từ máy này** trên Màn hình lớn. |
| Đổi thành phố thì báo kết quả hết hạn | Do kết quả quá 3 giờ hoặc server đã khởi động lại: chọn lại ảnh |
| Trang trắng hoặc giao diện cũ | Ctrl+Shift+R |
