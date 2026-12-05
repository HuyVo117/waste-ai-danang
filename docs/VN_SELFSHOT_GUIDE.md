# Hướng dẫn tập `vn_selfshot_test`: ảnh tự chụp ở Việt Nam

Tập này đo **domain shift**: model chính (YOLO, 9 nhóm) chạy trên ảnh rác ngoài đường ở Việt Nam thì kém đi bao nhiêu so với test set gốc. Kết quả ghi trong `docs/eval_vn_selfshot.md`.

Ba quy tắc không có ngoại lệ:

- **Không bao giờ dùng để train, chỉnh ngưỡng hay chọn model.**
  - Tập chỉ có thư mục `test/` và không nhận dataset ngoài.
  - Script train (`scripts/train_yolo_pilot.py`) từ chối thư mục này, và từ chối mọi ảnh trùng hash với ảnh đã khóa.
- **Chỉ ảnh nhóm tự chụp ở Việt Nam.** Không lấy ảnh trên mạng (lý do ở mục "Nguồn không được dùng" của `docs/OPENVOCAB_TEST_GUIDE.md`).
- **Gán nhãn hoàn toàn bằng tay.** Không dùng YOLO, Grounding DINO hay chế độ tự gán nhãn của công cụ làm điểm bắt đầu.

## Quy trình

```bash
backend/.venv-linux/bin/python eval/vn_selfshot.py prepare --src <thư mục một buổi chụp> \
    --session "06/12 Hoa Khanh" --place "Hòa Khánh Bắc, Liên Chiểu, Đà Nẵng"
# gán nhãn YOLO vào data/vn_selfshot_test/test/labels/ (thứ tự lớp: data/vn_selfshot_test/classes.txt)
backend/.venv-linux/bin/python eval/vn_selfshot.py check
backend/.venv-linux/bin/python eval/vn_selfshot.py lock --name vn_selfshot_test_v1
backend/.venv-linux/bin/python eval/vn_selfshot.py baseline --lock eval/locks/vn_selfshot_test_v1.lock
```

`prepare` làm các việc sau:

- xoay ảnh theo EXIF rồi **xóa toàn bộ metadata, kể cả GPS**;
- đặt tên ảnh theo hash và bỏ ảnh trùng;
- ghi session và nơi chụp vào `manifest.json`.

`--place` chỉ ghi phường/xã, quận/huyện, tỉnh/thành. Không ghi số nhà và không ghi tọa độ.

`baseline` chạy model chính trên tập này và trên test set gốc (`smoke_v3_test`) trong cùng một lần, cùng cấu hình.

## Chụp

- Mỗi buổi chụp ở một địa điểm là một session.
- Nên chụp nhiều nơi: Đà Nẵng là chính, thêm tỉnh khác nếu có. Chụp nhiều kiểu bối cảnh (lề đường, hẻm, chợ, bãi biển, điểm tập kết), đổi ánh sáng và khoảng cách.
- **Mỗi vật xuất hiện trong tối đa 3 ảnh.**
- **Tránh mặt người và biển số xe.** Nếu không tránh được thì cắt hoặc làm mờ trước khi chạy `prepare`. Không chụp vào trong nhà người khác.
- Mục tiêu tối thiểu:
  - khoảng 150 ảnh;
  - mỗi nhóm chính có ít nhất 30 vật (chai/lọ, lon, cốc, túi/màng/vỏ gói, đầu lọc, rác khác);
  - khoảng 20 ảnh không có rác, như lề đường sạch, gạch lát hay cống, để đo báo nhầm.

  Nhóm nào dưới 10 vật thì báo cáo ghi là số tham khảo.

## 9 nhóm

Thứ tự id phải đúng như `classes.txt`.

| id | Nhóm | Gồm | Không gán vào nhóm này |
|---:|---|---|---|
| 0 | `bottle_jar` Chai / lọ | chai nhựa, chai thủy tinh, lọ thủy tinh | cốc (2), lon (1) |
| 1 | `can` Lon | lon nước, lon đồ hộp | bình xịt (không gán) |
| 2 | `cup` Cốc | cốc giấy, cốc nhựa dùng một lần, cốc xốp, ly thủy tinh | bát, chén (không gán) |
| 3 | `carton` Hộp carton | hộp sữa giấy, hộp cơm giấy, thùng carton, hộp pizza, khay trứng giấy | túi giấy (5) |
| 4 | `cap_lid` Nắp | nắp chai nhựa hoặc kim loại, nắp hộp | |
| 5 | `bag_film_wrapper` Túi / màng / vỏ gói | túi ni lông, túi giấy, màng bọc, vỏ bánh kẹo/snack, bao PP, gói nhỏ (dầu gội, cà phê) | |
| 6 | `paper` Giấy | giấy báo, tạp chí, giấy ăn, giấy gói, giấy thường | hộp giấy (3), túi giấy (5) |
| 7 | `cigarette` Đầu lọc thuốc lá | đầu lọc, điếu thuốc | |
| 8 | `other_litter` Vật thể rác khác | rác **nhìn rõ được là gì** nhưng không thuộc 8 nhóm trên: hộp xốp đựng đồ ăn, ống hút, dây, dao muỗng nhựa, mảnh xốp, giày dép, tuýp kem… | xem dòng "Không box" ở dưới |

**Không box:**
- pin, bình xịt, kính vỡ, khẩu trang, găng tay, thức ăn thừa: các thứ này đi nhánh pin, nguy hại hoặc hữu cơ, ngoài 9 nhóm;
- đồ cồng kềnh (tủ, nệm, xe đạp…): thuộc tập `openvocab_test`;
- vật không phải rác.

Ảnh vẫn được giữ. Nếu model gọi những vật này là một trong 9 nhóm thì bị tính là báo nhầm, và đó là phép đo đúng.

**Mảnh rác không nhận ra là gì** (quá nhỏ hoặc quá mờ): không box. Ảnh có nhiều mảnh như vậy thì không dùng, và ghi tên ảnh vào `data/vn_selfshot_test/excluded.csv`.

Quy tắc vẽ box và phân công kiểm tra (người A gán, người B kiểm, người C rà 10%) giống `docs/OPENVOCAB_TEST_GUIDE.md`.
