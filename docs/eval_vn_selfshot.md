# Domain shift: model chính trên ảnh tự chụp ở Việt Nam

**Trạng thái (05/12/2026): chưa có số trên tập Việt Nam.** `data/vn_selfshot_test/` mới chỉ có cấu trúc thư mục, chưa có ảnh nào. Hướng dẫn: `docs/VN_SELFSHOT_GUIDE.md`. Lệnh `eval/vn_selfshot.py baseline` sẽ ghi đè file này bằng bảng so sánh hai tập.

## Baseline trên test set gốc (đo lại ngày 05/12/2026)

- Model chính `models/registry/detector/v1.0/best.pt` (SHA-256 `dc8f481be1668c96`, trùng với model backend đang nạp), YOLO26n, 9 nhóm, imgsz 640.
- Chạy trên NVIDIA GeForce RTX 4050 Laptop GPU, bằng `eval/run_eval.py`, bootstrap 1000 lần.

| Tập | Ảnh | Vật | mAP50 (CI95) | mAP50-95 (CI95) | Recall vật nhỏ (< 32×32 px) |
|---|---:|---:|---|---|---:|
| `smoke_v3_test` (phần test của waste_multisource_v3) | 11 | 115 | 0.225 (0.186–0.323) | 0.154 (0.107–0.244) | 0.00 (35 vật) |

| Nhóm | Vật | AP50 | CI95 (bootstrap theo ảnh) |
|---|---:|---:|---|
| `bottle_jar` | 9 | 0.638 | 0.260–0.995 |
| `can` | 3 | 0.789 | 0.210–0.995 |
| `cup` | 2 | 0.018 | 0.000–0.081 |
| `carton` | 4 | 0.143 | 0.009–0.533 |
| `cap_lid` | 8 | 0.128 | 0.000–0.452 |
| `bag_film_wrapper` | 17 | 0.140 | 0.015–0.567 |
| `paper` | 11 | 0.059 | 0.009–0.254 |
| `cigarette` | 20 | 0.006 | 0.000–0.033 |
| `other_litter` | 41 | 0.105 | 0.040–0.208 |

**Đọc số này thế nào:**
- Test gốc chỉ có **11 ảnh**, không phải tập chính thức theo kế hoạch v2. 6/9 nhóm có dưới 10 vật, và khoảng tin cậy rộng: 0,19–0,32.
- Kết quả trùng với scorecard ngày 01/12, tức là đo lại ra đúng số cũ.
- Tập test chéo PlastOPol (đang gán tay ở cổng 8004–8006) sẽ được thêm làm test gốc thứ hai khi đã khóa: `baseline --reference eval/locks/smoke_v3_test.lock <lock PlastOPol>`.
