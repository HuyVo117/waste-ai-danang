# Nhật ký train

File này được sinh tự động bằng `scripts/training_log.py` từ `runs/` và `eval/scorecards/`; đừng sửa tay.
Bản CSV để vẽ biểu đồ: `eval/training_runs.csv`. Số đo lấy từ `eval/run_eval.py` trên các tập đã khóa bằng hash,
ngưỡng 0,25; khoảng trong ngoặc là CI95 bootstrap. Ô trống: chưa đo trên tập đó.

## Detector (9 nhóm vật thể)

| Lần train | Ngày | Model | Ảnh | Epoch (chạy/đặt) | Ảnh train | Phút | mAP50 Val đã khóa (267 ảnh, 75% băng chuyền) | mAP50 Lề đường (122 ảnh) | mAP50 Chụp cận (160 ảnh, chai và lon) | Recall vật nhỏ lề đường | ms/ảnh | 12 ảnh demo | Demo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `yolo26n_multisource30_v1` | 10/11/2026 | yolo26n | 640 | 30/30 | 1655 | 23 | 0.264 [0.209–0.348] | 0.119 [0.093–0.184] | 0.733 [0.669–0.805] | 0.043 | 6.6 | 11/12 | đang chạy |
| `yolo26n_v4_640` | 12/12/2026 | yolo26n | 640 | 28/30 | 2451 | 17 | 0.221 [0.181–0.288] | 0.271 [0.184–0.443] |  | 0.333 | 6.4 | 7/12 |  |
| `yolo26n_v4_960` | 12/12/2026 | yolo26n | 960 | 30/30 | 2451 | 36 | 0.245 [0.199–0.327] | 0.280 [0.229–0.424] | 0.781 [0.719–0.845] | 0.406 | 7.3 | 10/12 |  |
| `yolo26n_v5a_960_e80` | 14/12/2026 | yolo26n | 960 | 67/80 | 2451 | 81 | 0.270 [0.222–0.355] | 0.280 [0.243–0.388] | 0.614 [0.543–0.697] | 0.449 | 7.3 | 9/12 |  |
| `yolo26s_v5b_960_e60` | 14/12/2026 | yolo26s | 960 | 39/60 | 2451 | 73 | 0.295 [0.247–0.375] | 0.351 [0.240–0.527] | 0.519 [0.473–0.595] | 0.435 | 7.9 | 3/12 |  |
| `yolo26n_v6_960` | 16/12/2026 | yolo26n | 960 | 80/80 | 3283 | 125 | 0.179 [0.157–0.238] | 0.271 [0.234–0.369] | 0.993 [0.989–0.995] | 0.464 | 6.9 | 9/12 |  |
| `yolo26n_v7a_960` | 16/12/2026 | yolo26n | 960 | 80/80 | 5518 | 217 | 0.228 [0.193–0.314] | 0.273 [0.238–0.376] | 0.826 [0.773–0.882] | 0.478 | 7.3 | 7/12 |  |
| `yolo26n_v7b_960` | 17/12/2026 | yolo26n | 960 | 80/80 | 7143 | 278 | 0.222 [0.186–0.302] | 0.335 [0.269–0.527] | 0.845 [0.799–0.889] | 0.420 | 7.0 | 7/12 |  |
| `yolo26n_v7c_960` | 17/12/2026 | yolo26n | 960 | 80/80 | 5628 | 220 | 0.211 [0.178–0.289] | 0.278 [0.236–0.383] | 0.753 [0.682–0.818] | 0.493 | 6.8 | 7/12 |  |

### Thay đổi ở từng lần

- `yolo26n_multisource30_v1`: Model demo gốc. 1.655 ảnh train: WaRP (băng chuyền) 1.000, TACO 600, ảnh đường phố không rác 55.
- `yolo26n_v4_640`: v4: bỏ 291 ảnh TACO thiếu giấy phép, thêm 1.087 ảnh pLitterStreet (lề đường Đông Nam Á).
- `yolo26n_v4_960`: Như v4-640, ảnh 960 px để thấy vật nhỏ. Ứng viên dự phòng, chọn sau khi đã thấy điểm; checkpoint chọn trên smoke, epoch 29/30 (ADR D14). Đo 16/12: đạt 4 điều kiện mục 6 (CPU 44 ms, pytest --run-model-tests đạt, 10/12 ảnh demo qua backend). Đổi làm model demo rồi quay về v1.0 cùng ngày 16/12 (ADR D16, D17): không chỉ sai thùng lần nào, nhưng chỉ đúng thùng ít hơn trên ảnh chụp cận (12 ảnh demo 5 so với 8; cận cảnh 87 so với 98 trên 182 vật). Lề đường tốt hơn hẳn (37 so với 5 vật đúng thùng).
- `yolo26n_v5a_960_e80`: Như v4-960, đặt 80 epoch, dừng sớm ở 67 (v4 chạy hết 30 epoch mà điểm còn tăng).
- `yolo26s_v5b_960_e60`: Như v4-960, model lớn hơn (YOLO26s), đặt 60 epoch, dừng sớm ở 39 (tốt nhất epoch 19). Bị ngắt 2 lần (epoch 14, 29) và chạy tiếp bằng --resume. KHÔNG dùng: trên 12 ảnh demo chụp cận chỉ nhận đúng 3/12 (model cũ 11/12, v5a 9/12): overfit, mất khả năng nhận vật chụp gần; hai tập đã khóa không có ảnh cận nên không thấy lỗi này.
- `yolo26n_v6_960`: Kế hoạch docs/KE_HOACH_CAI_TIEN_DETECTOR.md: tập v5 = v4 + 800 ảnh Drinking Waste (chai, lon chụp gần, CC0) + nhân đôi TACO; chọn checkpoint trên 10% cắt từ train, không còn dùng tập val đã khóa. KHÔNG triển khai (trượt tiêu chí mục 6): smoke 0.179 (thấp hơn model demo 0.085), 12 ảnh demo 9/12 (cần ≥10; sai nắp chai, vòng nhựa, cốc). Lưu ý: cận cảnh 0.993 bị thổi phồng vì cùng nguồn Drinking Waste với train (khác vật, cùng cách chụp); smoke của mọi run trước đều có lợi vì tập đó từng dùng để chọn checkpoint, v6 là run duy nhất được chấm smoke công bằng.
- `yolo26n_v7a_960`: Đợt 1 của v7 (16/12): train v4 + 3.739 ảnh nhóm tự gắn nhãn (phần lớn Garbage Dataset nền trơn), 11 lớp (ADR D18), chấm trên tập khóa 9 lớp bằng cách gộp xốp/y tế vào other_litter. Không đạt D15: smoke thấp hơn v1.0 0,036 (cho phép 0,02), ảnh demo 7/12 (cần ≥10), đúng thùng trên 12 ảnh demo 7 so với 8. Tốt hơn v1.0 ở lề đường (mAP50 0,273 so với 0,119; 42 so với 5 vật đúng thùng) và chụp cận (105 so với 98 vật đúng thùng); không chỉ sai thùng lần nào. Không đổi model demo.
- `yolo26n_v7b_960`: Đợt 2 của v7 (16–17/12): như v7a (3.912 ảnh nhóm) + Roboflow cigarette-butts 1.135 ảnh và rac-thai-con-lai 498 ảnh (xốp, y tế, túi, khăn giấy), batch 12, best epoch 64/80. Không đạt D15: smoke mAP50 0,222 (v1.0 0,264), ảnh demo 7/12, đúng thùng demo 7 so với 8, cận cảnh 97 so với 98. mAP50-95 tốt nhất đến nay ở lề đường (0,199) và cận cảnh (0,615); precision cận cảnh 0,93 nhưng recall 0,52 (bỏ sót 59/182). Không sai thùng lần nào. Không đổi model demo.
- `yolo26n_v7c_960`: Thí nghiệm 17/12: như v7b nhưng chỉ giữ 50% ảnh nhóm gắn không có lớp hiếm (--pool-keep 0.5, bỏ 1.683 ảnh nền trơn); dừng ở epoch 63 theo yêu cầu, train tiếp bằng --resume đến 80. Kém v7b ở cả 3 tập khóa (mAP50-95 smoke 0,153, lề đường 0,173, cận cảnh 0,549), ảnh demo 7/12, cận cảnh 85 đúng thùng và 2 SAI THÙNG. Giả thuyết "ảnh nền trơn làm kém" không được ủng hộ: bỏ bớt chúng làm kết quả tệ hơn. Không đổi model demo.

## Bộ sàng lọc pin (battery / not_battery)

| Lần train | Ngưỡng | Precision test | Recall test | Ảnh train/val/test | Trạng thái |
|---|---|---|---|---|---|
| `yolo26n_cls_multisource_v2` | 0.95 | 0.998 | 0.981 | 2404/646/760 | experimental_development_only |
