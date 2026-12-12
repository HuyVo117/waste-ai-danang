# Detector v4 (12/12/2026): thêm ảnh rác lề đường pLitterStreet

Ứng viên, **chưa thay model demo**. Demo vẫn chạy `yolo26n_multisource30_v1` (registry `v1.0`).

## Thay đổi so với model đang chạy

- Dữ liệu train `waste_multisource_v4`: 2.451 ảnh, trước đây là 1.655.
  - Bỏ 291 ảnh TACO thiếu tham chiếu giấy phép (`data/quarantine/license_missing_v1`); model cũ được train trước khi có quy tắc này.
  - Thêm 1.087 ảnh pLitterStreet (CC BY 4.0, lề đường Thái Lan, Sri Lanka, vùng Mekong), lấy từ phần train và val của bộ này, ánh xạ chặt theo `configs/label_maps/plitterstreet.yaml`, bỏ cả ảnh nếu có box bị bỏ, bỏ ảnh không có box nào.
- Chỉ tải 1.209 ảnh cần dùng (1,2 GB) từ file zip 13,7 GB trên Zenodo: `scripts/fetch_plitterstreet_images.py`.
- Dựng tập: `scripts/build_waste_multisource_v4.py`. Train: `scripts/train_yolo_pilot.py --imgsz 640|960`, 30 epoch, batch 8, seed 42.
- Tập đánh giá mới `plitter_test_v1`: 122 ảnh từ phần test của pLitterStreet, không dùng để train, khóa bằng hash (`eval/locks/plitter_test_v1.lock`).

## Kết quả (eval/run_eval.py, ngưỡng 0,25, CI95 bootstrap)

| Model | `smoke_v3_val` (267 ảnh, 75% ảnh băng chuyền WaRP) mAP50 | `plitter_test_v1` (122 ảnh lề đường) mAP50 | Recall vật nhỏ (lề đường) |
|---|---|---|---|
| Đang chạy (v1.0, 640) | 0,264 [0,210; 0,348] | 0,119 [0,093; 0,184] | 4,3% |
| v4, 640 | 0,221 [0,181; 0,288] | 0,271 [0,184; 0,443] | |
| **v4, 960** | 0,246 [0,199; 0,327] | **0,280 [0,229; 0,424]** | **40,6%** |

v4-960 trên ảnh lề đường:
- túi, màng, vỏ gói: recall 22% → 61%, AP50 0,30 → 0,59;
- chai, lọ: AP50 0,11 → 0,32.

v4-960 trên `smoke_v3_val`:
- chai, lon, hộp carton tăng nhẹ;
- nắp (AP50 0,15 → 0,06), đầu lọc thuốc lá (0,10 → 0,07), cốc và túi giảm. Đây là các lớp chủ yếu đến từ TACO, mà v4 bỏ 291 ảnh TACO vì thiếu giấy phép.

Thời gian chạy: 7,0 ms/ảnh so với 5,9 ms/ảnh (p50, GPU RTX 4050).

## Giới hạn

- Khoảng tin cậy trên `smoke_v3_val` chồng lên nhau, nên chưa kết luận được là tăng hay giảm. Trên ảnh lề đường, hai khoảng không chồng nhau.
- `plitter_test_v1` cùng nguồn với dữ liệu train mới (khác ảnh, cùng kiểu camera và địa điểm). Đây không phải ảnh Đà Nẵng. `vn_selfshot_test` vẫn trống.
- pLitterStreet chỉ ánh xạ được 4 nhóm (chai, cốc, túi, rác khác). Các lớp lon, carton, giấy, nắp, đầu lọc không có thêm dữ liệu.
- Muốn đưa v4-960 vào demo thì cần người duyệt, đăng ký registry mới (hash, `imgsz` 960) và chạy lại test tích hợp.
