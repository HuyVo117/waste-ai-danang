# PoC embedding-gallery cho sàng lọc pin (Sprint 1 S1.3)

Chạy ngày **01/12/2026** trên RTX 4050 Laptop (CUDA, PyTorch 2.14.1+cu126,
driver 595.99.02). Đây là **thử nghiệm phát triển**, không thay model pin v2 đang
dùng trong API, không train lại mạng; chỉ dùng feature đóng băng.

## Cách làm

- Dataset `data/processed/battery_multisource_v2` (manifest SHA-256
  `84c812e8…6786540`), cùng split val/test với classifier pin v2.
- `exclusions.json` (license quarantine, SHA-256 `04b7d664…07d953`) được áp
  bắt buộc; với tập pin này nó loại **0 ảnh** (quarantine chỉ chạm ảnh TACO).
- Gallery = **chỉ train**. Loại khỏi gallery mọi ảnh trùng SHA-256, trùng
  `physical_object_id` hoặc gần trùng (dHash Hamming ≤ 4) với val/test:
  **611 ảnh bị loại**, còn 1.793 (597 pin / 1.196 không pin).
- Val 646 (507/139), test 760 (589/171). Ngưỡng chọn **chỉ trên val**: ngưỡng
  cao nhất đạt val recall ≥ 95%. Test báo cáo một lần.
- Model ghim revision Hub: `facebook/dinov2-small@ed25f3a3`,
  `google/siglip-base-patch16-384@41aec1c8`. Scorer: kNN (k=10, cosine có trọng
  số) và linear probe (logistic regression, class-balanced) trên gallery.

Lệnh tái lập (từ gốc repo):

```bash
export HF_HUB_OFFLINE=1
for m in dinov2-small siglip-base-384; do
  experiments/embedding/.venv/bin/python experiments/embedding/build_gallery.py --task battery --model $m --device cuda
done
experiments/embedding/.venv/bin/python experiments/embedding/run_poc.py --task battery \
    --models dinov2-small siglip-base-384 --device cuda
```

Report gốc (không commit, nằm trong `.gitignore`):
`experiments/embedding/reports/poc_battery_20261201_211938.json`.

## Kết quả trên development holdout (test)

| Model | Scorer | Ngưỡng | TP | FP | FN | TN | Precision | Recall | Kaggle FPR | Kaggle recall | RecyBat recall | p50 / p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DINOv2-small | kNN@10 | 0.580 | 578 | 1 | 11 | 170 | 99.83% | 98.13% | 0.58% | 100.00% | 97.63% | 51 / 85 |
| DINOv2-small | linear probe | 0.201 | 559 | 10 | 30 | 161 | 98.24% | 94.91% | 5.85% | 100.00% | 93.55% | 51 / 85 |
| SigLIP-base-384 | kNN@10 | 0.528 | 560 | 0 | 29 | 171 | 100.00% | 95.08% | 0.00% | 100.00% | 93.76% | 77 / 106 |
| SigLIP-base-384 | linear probe | 0.196 | 575 | 3 | 14 | 168 | 99.48% | 97.62% | 1.75% | 100.00% | 96.99% | 77 / 106 |

Test gồm 124 pin + 171 không pin từ Kaggle và 465 pin RecyBat (chỉ positive).
Mọi cấu hình đều có val recall 95,07% (482/507) do quy tắc chọn ngưỡng.

So với classifier pin v2 (`MULTISOURCE_BATTERY_RESULTS.md`): tổng TP/FP/FN/TN
của DINOv2 kNN **trùng** v2 (578/1/11/170) nhưng lỗi nằm ở nguồn khác — v2 bỏ
sót 11 pin **Kaggle** (recall Kaggle 91,13%), DINOv2 kNN bỏ sót 11 pin
**RecyBat** và không sót pin Kaggle nào. Hai cách bổ sung cho nhau chứ không
phải một cách vượt trội.

## Giới hạn — đọc trước khi dùng con số

- Development holdout, **không phải kiểm định ngoài miền độc lập**, càng không
  phải ảnh Đà Nẵng. RecyBat đã dùng để chẩn đoán v1 và phát triển v2.
- RecyBat test chỉ có positive: không đo được precision/FPR trên nguồn này.
- Kaggle chỉ có 124 pin / 171 không pin trong test: 1 FP ≈ 0,58% FPR; khoảng
  tin cậy rộng.
- Kaggle không có ID vật thể; gần trùng chỉ lọc bằng dHash.
- Latency đo trên máy này, một process, batch 1, gồm đọc đĩa + decode +
  tiền xử lý + embed + kNN.
- Kết quả âm tính không chứng minh vật an toàn (xem `HAZARD_ROADMAP_DANANG.md`).
