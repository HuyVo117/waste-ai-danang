# Hướng dẫn gán nhãn — taxonomy v2

Phiên bản guide: **1.0 (01/12/2026)**. Áp dụng cho `train_v2`, `val_dev` và mọi tập test v1 (`test_cross_v1`, `test_local_v1`, `test_negative_v1`, `test_hazard_v1`). Nguồn lớp: `configs/taxonomy_v2.yaml`, quyết định ADR D7 trong `docs/DECISIONS.md`.

Đọc hết guide trước khi duyệt ảnh đầu tiên. Sửa guide sau khi đã gán test thì phải tạo phiên bản test mới (`v2`), không sửa `v1`.

## 1. Mỗi box có 2 nhãn

| Trường | Giá trị | Ghi chú |
|---|---|---|
| `group` | 1 trong 11 nhóm ở mục 3 | Dùng để train detector |
| `material` | `plastic`, `paper`, `metal`, `glass`, `food`, `residual`, `unknown` | Vật liệu **nhìn thấy được**. Không nhìn chắc thì ghi `unknown`, không đoán |
| `food_residue` | `yes`, `no`, `unknown` | Chỉ bắt buộc với cốc, giấy, carton, túi & màng; dính thức ăn thì luồng xử lý chuyển sang Còn lại |

Thiếu nhãn `material` thì không làm được RQ1 (bảng ánh xạ so với classifier vật liệu). Với `medical` và `other_litter`, `material` để `unknown` nếu không rõ.

## 2. Quy tắc vẽ box

1. **Ôm sát phần nhìn thấy** của vật, không ôm phần bị che hay phần bóng đổ.
2. **Bị che:** vật bị che quá nửa nhưng vẫn nhận ra là gì thì vẫn gán. Không nhận ra thì đánh dấu **vùng bỏ qua** (`ignore`), không gán bừa vào `other_litter`.
3. **Quá nhỏ:** vật nhỏ đến mức không nhận ra loại (thường cạnh ngắn dưới khoảng 10 px trên ảnh gốc) thì vẽ vùng `ignore`.
4. **Một vật một box.** Chai còn gắn nắp là 1 box `bottle`; nắp rời là box `cap_lid` riêng. Lon bẹp vẫn là `can`.
5. **Đống rác chồng lên nhau:** gán từng vật nhận ra được. Không vẽ một box bao cả đống.
6. **Túi đựng rác:** box cho chính cái túi (`bag_film`), cộng box cho các vật nhìn rõ nằm ngoài hoặc lộ ra khỏi túi.
7. **Mảnh vỡ:** mảnh của cùng một vật nằm sát nhau thì 1 box; nằm rời nhau thì mỗi mảnh nhận ra được 1 box.
8. **Không phải rác:** vật đang được cầm, đang dùng hoặc bày bán thì không gán. Chỉ gán vật nằm trên mặt đất, trong thùng, bãi rác hoặc rõ ràng đã bị bỏ đi.
9. **Ảnh negative** (`test_negative_v1`): người duyệt xác nhận ảnh không chứa vật nào thuộc 11 nhóm. Có dù chỉ một vật thì chuyển ảnh sang tập khác.

## 3. 11 nhóm vật thể

| # | `group` | Gồm | Không gồm / dễ nhầm | Vật liệu mặc định |
|---|---|---|---|---|
| 0 | `bottle` | Chai nhựa trong, chai nhựa khác, chai thủy tinh, lọ thủy tinh | Cốc (miệng rộng, không có cổ chai) → `cup`; hộp sữa giấy → `carton` | `plastic`; thủy tinh thì ghi `glass` |
| 1 | `can` | Lon nước, lon/hộp thực phẩm bằng kim loại | Bình xịt (aerosol) → `other_litter`; khoen lon rời → `other_litter` | `metal` |
| 2 | `cup` | Cốc/ly giấy, cốc nhựa dùng một lần, cốc thủy tinh | **Cốc xốp → `styrofoam`**; nắp cốc rời → `cap_lid` | Không có mặc định: luôn ghi vật liệu nhìn thấy |
| 3 | `paper` | Giấy thường, giấy tạp chí, giấy gói, **túi giấy** | **Giấy ăn/khăn giấy → `other_litter`**; hộp, thùng bìa → `carton` | `paper` |
| 4 | `cigarette` | Đầu lọc thuốc lá | Vỏ bao thuốc → `carton` hoặc `bag_film` theo vật liệu | `residual` |
| 5 | `cap_lid` | Nắp chai nhựa/kim loại, nắp hộp nhựa/kim loại | Khoen lon → `other_litter` | `plastic`; nắp kim loại ghi `metal` |
| 6 | `bag_film` | Màng nhựa, vỏ bao bì nhựa, túi nilon, túi đựng rác, gói snack, túi PP, túi giấy tráng nhựa | **Túi giấy → `paper`** | `plastic` |
| 7 | `medical` | Khẩu trang, găng tay, bơm/kim tiêm | Vỉ/hộp thuốc (lớp `medicine` của Roboflow bị bỏ) → `other_litter` | `unknown`; luồng `HAZARD` |
| 8 | `styrofoam` | Mảnh xốp, hộp xốp đựng thức ăn, **cốc xốp** | Khay nhựa cứng → `other_litter` | `residual` |
| 9 | `carton` | Thùng/hộp carton, hộp sữa giấy, hộp cơm giấy, khay trứng giấy, hộp pizza, **lõi giấy vệ sinh** | Giấy rời → `paper` | `paper` |
| 10 | `other_litter` | Mọi vật thải còn lại nhận ra được nhưng không thuộc 10 nhóm trên: nhựa khác, ống hút, giấy bạc, mảnh thủy tinh vỡ, dây, giày, **giấy ăn**, khoen lon, bình xịt, **pin** | Vật không nhận ra → vùng `ignore` | `unknown` |

Ánh xạ từ nhãn TACO gốc sang 11 nhóm nằm trong `configs/taxonomy_v2.yaml`. Bốn chỗ khác bản v1: túi giấy, giấy ăn, cốc xốp, lõi giấy vệ sinh.

## 4. Trường hợp đặc biệt

- **Pin** không phải lớp của detector. Gán box `other_litter` và bật cờ `battery_visible`. Ảnh có cờ này được dùng cho `test_hazard_v1`.
- **Rác y tế:** chỉ gán `medical` khi nhìn rõ hình dạng khẩu trang, găng tay hoặc bơm/kim tiêm. Không suy ra rác y tế từ bối cảnh (ví dụ ảnh chụp gần bệnh viện). **Không chạm, không thu gom, không dàn dựng** rác y tế đã dùng để chụp ảnh.
- **Ảnh Roboflow medical-waste (v1, ảnh màu)** là ảnh phân loại, không có box: box do Teacher gợi ý, người duyệt sửa. Đã khử trùng lặp còn 1 ảnh mỗi ảnh gốc; ảnh bị Roboflow kéo giãn về 640×640 nên tỉ lệ vật có thể méo — vẫn ôm sát vật như nhìn thấy.
- **Vật phản chiếu hoặc trong suốt** (chai nhựa trong, lon bóng): ôm theo đường viền vật, không ôm vệt phản chiếu.

## 5. Quy trình duyệt (Teacher gợi ý, người quyết)

1. Teacher gợi ý box và nhóm. Người duyệt xử lý **mọi** gợi ý (kể cả box bị ẩn): Chấp nhận / Sửa / Xóa / Thêm.
2. Người duyệt điền `material` và `food_residue` cho từng box.
3. Hệ thống ghi thời gian duyệt mỗi ảnh và tỉ lệ chấp nhận gợi ý của Teacher (dữ liệu cho RQ5).
4. **Tập test:** mọi ảnh phải được người duyệt toàn bộ. Không đưa nhãn Teacher chưa duyệt vào test.
5. **Kiểm tra đồng thuận** trên 30 ảnh test:
   - Người gán tự duyệt lại sau ít nhất 3 ngày, không xem nhãn cũ.
   - Một thành viên khác duyệt độc lập (khoảng 1 giờ).
   - Box khớp khi IoU ≥ 0,5 và cùng `group`; nhãn `material` tính Cohen's κ.
   - **κ < 0,6** thì sửa guide (tăng phiên bản), rồi duyệt lại.
6. Đo tốc độ thật sau 50 ảnh đầu. Chậm hơn ước tính thì giảm số ảnh `train_v2`, không giảm tập test.

## 6. Việc còn thiếu trong guide

- Ảnh ví dụ đúng/sai cho từng nhóm: bổ sung từ 50 ảnh duyệt đầu tiên (chưa có ảnh nào được duyệt lúc viết bản 1.0).
- ~~Giao diện duyệt chưa có 11 nhóm và các trường mới~~: đã nâng cấp 01/12 (workspace schema 2, xem `docs/TEACHER_STUDENT_PIPELINE.md`).
