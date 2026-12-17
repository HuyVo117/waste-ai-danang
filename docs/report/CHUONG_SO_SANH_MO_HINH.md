# Chương: So sánh các mô hình, quá trình huấn luyện và ảnh hưởng của dữ liệu

> Phạm vi: chương này tổng hợp mọi mô hình nhóm đã dùng trong đề tài, từ bộ phân loại MobileNetV3 ban đầu
> đến các lần huấn luyện bộ phát hiện YOLO (v1.0 đến v7c). Với mỗi mô hình, chương trình bày cách huấn luyện,
> dữ liệu, điểm số, nguyên nhân của kết quả, ưu điểm và nhược điểm. Phần cuối rút ra bài học về thu thập dữ liệu
> và đề xuất cho tính năng chụp ảnh bằng điện thoại.
>
> Nguồn số liệu: `docs/TRAINING_LOG.md`, `eval/training_runs.csv`, `eval/scorecards/*.json`,
> `eval/candidates/*/`, `docs/DECISIONS.md` (ADR D14–D19), `docs/KE_HOACH_CAI_TIEN_DETECTOR.md` và
> `checkpoints/*.json`. Hình được sinh lại bằng `scripts/report_figures.py`.

## 1. Tổng quan các thế hệ mô hình

Đề tài đi qua hai cách tiếp cận. Cách thứ nhất là **phân loại ảnh**: cả bức ảnh nhận một nhãn vật liệu.
Cách thứ hai là **phát hiện vật thể**: mô hình khoanh từng vật trong ảnh và gán nhóm vật. Sau đó Decision Engine
dựa vào nhóm vật, độ tin cậy, kích thước box và quy định của thành phố để chỉ thùng.

**Bảng 1. Các mô hình trong đề tài**

| Mô hình | Loại bài toán | Đầu ra | Dữ liệu chính | Trạng thái |
|---|---|---|---|---|
| MobileNetV3-Large | Phân loại ảnh | 1 nhãn vật liệu cho cả ảnh (6, sau đó 7 lớp) | RealWaste + Kaggle Garbage Classification | Mô hình đầu tiên; nay là mã cũ (legacy) |
| YOLO26n v1.0 | Phát hiện vật thể | Box và 9 nhóm vật | WaRP, TACO, ảnh không rác (1.655 ảnh) | **Mô hình demo hiện tại** (ADR D19) |
| YOLO26n/s v4 → v7c | Phát hiện vật thể | Box và 9 nhóm vật (v7: 11 nhóm) | Thêm dần pLitterStreet, Drinking Waste, ảnh nhóm tự gắn nhãn, Roboflow | 8 lần train thử nghiệm, không lần nào thay được v1.0 |
| YOLO26n-cls (pin) | Phân loại 2 lớp | `battery` / `not_battery` | Nhiều nguồn, 2.404 ảnh train | Thử nghiệm, chạy tách riêng |

Chín nhóm vật của detector là `bottle_jar`, `can`, `cup`, `carton`, `cap_lid`, `bag_film_wrapper`, `paper`,
`cigarette`, `other_litter`. Từ v7 thêm `styrofoam` và `medical` (ADR D18). Khi chấm v7 trên các tập test 9 nhóm,
hai lớp mới được gộp vào `other_litter`.

## 2. Mô hình đầu tiên: MobileNetV3-Large phân loại vật liệu

### 2.1. Cách huấn luyện

- **Kiến trúc:** MobileNetV3-Large của torchvision, trọng số ImageNet. Thay lớp cuối bằng `Linear(1280, số lớp)`
  rồi fine-tune (học chuyển giao).
- **Dữ liệu:** gộp hai bộ công khai RealWaste và Kaggle Garbage Classification, ánh xạ về các lớp vật liệu
  `plastic`, `paper`, `metal`, `glass`, `organic`, `other`. Bản sau thêm lớp `medical`.
- **Tiền xử lý:** `Resize(256) → CenterCrop(224) → Normalize(ImageNet)`.
- **Huấn luyện:** 10 epoch, lịch học cosine bắt đầu từ lr = 0,001. Bản 7 lớp mất 1.469 giây (khoảng 24,5 phút).
  Bản 6 lớp được huấn luyện trên RTX 3050 Laptop 4 GB.
- **Khi chạy:** lấy softmax, trả về 3 nhãn cao nhất. Nếu độ tin cậy dưới 0,65 thì báo "không chắc chắn".
  Ngưỡng này được chọn trên 1.978 ảnh val.

### 2.2. Kết quả (số lưu từ lần huấn luyện trước, chưa đo lại trên máy hiện tại)

> Các số dưới đây lấy từ `checkpoints/test_evaluation.json`, `checkpoints/p2_calibration_audit.json` và tài liệu
> lưu trữ `docs/archive/mobilenet-v0/`. Chúng do nhóm đo trên máy cũ. Máy hiện tại không còn file trọng số
> MobileNet, nên chưa đo lại được.

**Bảng 2. Kết quả MobileNetV3 trên tập test của chính bộ dữ liệu**

| Chỉ số | Bản 6 lớp | Bản 7 lớp (thêm `medical`) |
|---|---|---|
| Accuracy | 95,98% | 94,56% |
| Macro precision | 95,41% | 94,18% |
| Macro recall | 95,85% | 94,59% |
| Macro F1 | 95,61% | 94,34% |
| Weighted F1 | 95,99% | 94,57% |
| Val accuracy tốt nhất | 96,36% | 94,94% (epoch 10) |
| Số ảnh test (tổng support) | 1.988 | 2.223 |

**Bảng 3. F1 từng lớp (bản 7 lớp)**

| plastic | paper | metal | glass | organic | other | medical |
|---|---|---|---|---|---|---|
| 0,905 | 0,959 | 0,891 | 0,961 | 0,968 | 0,945 | 0,975 |

Nhận xét:

- Độ chính xác trên tập test của chính bộ dữ liệu là **khá tốt, khoảng 95%**.
- `plastic` và `metal` thấp nhất. Ma trận nhầm lẫn của bản 6 lớp cho thấy nhựa bị nhận thành kim loại 12 lần và
  thành thủy tinh 8 lần, trên 269 ảnh nhựa. Ba vật liệu này đều hay xuất hiện dưới dạng chai, lon, hộp bóng.
- Đường học (bản 7 lớp): train accuracy tăng từ 77,1% lên 99,2%, val accuracy từ 81,0% lên 94,9%. Khoảng cách
  khoảng 4 điểm phần trăm ở cuối cho thấy mô hình bắt đầu học thuộc tập train.
- **Hiệu chỉnh độ tin cậy** (bản 6 lớp): temperature scaling với T = 1,64 giảm sai số hiệu chỉnh ECE trên test
  từ 0,021 xuống 0,012. Nghĩa là sau hiệu chỉnh, độ tin cậy mô hình báo ra gần với tỉ lệ đúng thật hơn.

### 2.3. Ưu điểm và nhược điểm

| Ưu điểm | Nhược điểm |
|---|---|
| Nhẹ, nhanh (tài liệu cũ ghi khoảng 50 ms/ảnh), dễ huấn luyện (khoảng 24 phút) | Mỗi ảnh chỉ một nhãn. Ảnh có nhiều vật thì kết quả chỉ phản ánh vật nổi bật nhất |
| Độ chính xác cao trên dữ liệu cùng nguồn (khoảng 95%) | Không cho biết vật nằm ở đâu, nên không khoanh được vật cho người dùng xem |
| Độ tin cậy đã hiệu chỉnh; có ngưỡng "không chắc chắn" | Bộ dữ liệu phần lớn là một vật, nền đơn giản. Điểm cao trên test cùng nguồn chưa chứng minh được độ chính xác với ảnh chụp ngoài đời |
| Dễ giải thích bằng Grad-CAM | Nhãn vật liệu chưa đủ để chỉ thùng: nắp chai, cốc, đầu lọc thuốc lá cần biết *loại vật*, không chỉ vật liệu |
| | Luôn trả về một trong 7 lớp, kể cả khi ảnh không có rác. Phải thêm bộ lọc ảnh không phải rác |

### 2.4. Vì sao chuyển sang bộ phát hiện vật thể

Nhóm chuyển sang YOLO vì các lý do thiết kế ở trên, không phải vì MobileNet có điểm thấp:

1. Ảnh người dùng chụp thường có nhiều vật. Detector trả về từng vật kèm box.
2. Quyết định bỏ thùng nào phụ thuộc vào loại vật (chai, lon, cốc, nắp, túi, đầu lọc), trạng thái (sạch, bẩn)
   và quy định địa phương. Decision Engine cần đầu vào theo từng vật.
3. Detector có thể "không thấy gì". Khi đó hệ thống báo không tìm thấy vật, không ép ảnh vào một lớp.

**Lưu ý khi so sánh:** accuracy 95% của MobileNet và mAP 0,2–0,8 của YOLO **không so sánh trực tiếp được**.
Hai bên đo hai bài toán khác nhau trên hai bộ test khác nhau. Phân loại chỉ cần đoán đúng một nhãn cho cả ảnh.
Phát hiện phải tìm đủ mọi vật, khoanh box trùng khít (IoU) và gán đúng nhóm cho từng vật.

## 3. Cách đánh giá các detector

### 3.1. Các tập test đã khóa

Mọi tập test được khóa bằng hash trong `eval/locks/` trước khi so sánh. `eval/run_eval.py` từ chối chạy nếu tập
test bị sửa. Tất cả đều do người gắn nhãn tay.

| Tập | Số ảnh / số vật | Nội dung | Ghi chú |
|---|---|---|---|
| `smoke_v3_val` (smoke) | 267 / 824 | Khoảng 75% ảnh băng chuyền phân loại rác | Trước v6, tập này cũng dùng để chọn checkpoint, nên điểm của v1.0 → v5b trên tập này hơi lạc quan |
| `plitter_test_v1` (lề đường) | 122 / 193 | Rác lề đường Đông Nam Á, vật nhỏ | |
| `closeup_test_v1` (chụp cận) | 160 / 182 | Chai và lon chụp gần | Cùng nguồn Drinking Waste với dữ liệu train của v6 |
| 12 ảnh demo | 12 | Vật chụp cận bằng điện thoại | Chọn khi v1.0 đang chạy demo |

### 3.2. Các chỉ số

- **mAP50-95**: độ chính xác trung bình trên các ngưỡng IoU từ 0,50 đến 0,95, có CI95 bootstrap 1.000 lần.
  Đây là chỉ số ưu tiên số 1 của nhóm.
- **mAP50**: như trên nhưng chỉ ở IoU 0,50.
- **Recall và precision ở ngưỡng tin cậy 0,25**, ngưỡng ứng dụng dùng. Recall: tìm thấy bao nhiêu phần trăm vật.
  Precision: bao nhiêu phần trăm box đúng nhóm.
- **Kết quả theo thùng** (Đà Nẵng): mỗi vật được xếp vào *đúng thùng*, *sai thùng*, *REVIEW* (hệ thống
  hỏi lại người dùng vì độ tin cậy dưới 0,50, vật quá nhỏ hoặc là `other_litter`) hoặc *bỏ sót*.
  Sai thùng là lỗi nặng nhất. REVIEW không phải lỗi nhưng không giúp được người dùng.
- **Ảnh demo đúng nhóm (x/12)** và **độ trễ CPU**.

Thứ tự ưu tiên: mAP50-95 > recall > precision > tốc độ. Riêng ba điều kiện an toàn là bắt buộc (ADR D15):
**không vật nào sai thùng, ảnh demo đúng ít nhất 10/12, CPU dưới 100 ms.** Một model chỉ được thay model demo khi
đạt mọi điều kiện của D15 so với v1.0.

## 4. Quá trình huấn luyện detector qua từng lần

### 4.1. Cấu hình chung

- Ultralytics 8.4.208, YOLO26 pretrained COCO.
- Từ v4: AdamW, lr0 = 0,001, lrf = 0,01, lịch học cosine, seed 42, AMP, tắt mosaic 3 epoch cuối.
  Batch 8 (v7b, v7c: batch 12). Ultralytics cộng dồn gradient đến 64 ảnh mỗi bước cập nhật.
- Từ v4: GPU RTX 4050 Laptop 6 GB. v1.0 được train trên một máy Windows khác; file cấu hình của lần đó không còn.
- **Đo batch ở 960 px:** batch 8 mất 100,6 giây/epoch, dùng 3,4 GB VRAM. Batch 12: 83,6 giây, 4,9 GB (nhanh hơn 17%).
  Batch 16: 105,9 giây, 5,7 GB (chậm hơn vì gần hết VRAM).

### 4.2. Bảng cấu hình từng lần

**Bảng 4. Cấu hình và dữ liệu từng lần train**

| Lần | Model | Ảnh (px) | Epoch chạy/đặt | Ảnh train | Thời gian | Chọn checkpoint trên | Thay đổi so với lần trước |
|---|---|---|---|---|---|---|---|
| v1.0 | YOLO26n | 640 | 30/30 | 1.655 | 23 phút | val của bộ v3 (smoke) | Model gốc: WaRP 1.000, TACO 600, ảnh không rác 55 |
| v4-640 | YOLO26n | 640 | 28/30 | 2.451 | 17 phút | smoke | Bỏ 291 ảnh TACO thiếu giấy phép; thêm 1.087 ảnh pLitterStreet (lề đường) |
| v4-960 | YOLO26n | 960 | 30/30 | 2.451 | 36 phút | smoke (epoch 29) | Như v4-640, ảnh lớn hơn để thấy vật nhỏ |
| v5a | YOLO26n | 960 | 67/80 | 2.451 | 81 phút | smoke | Train lâu hơn, vì v4 hết 30 epoch mà điểm còn tăng |
| v5b | YOLO26s | 960 | 39/60 | 2.451 | 73 phút | smoke (epoch 19) | Model lớn hơn (YOLO26s) |
| v6 | YOLO26n | 960 | 80/80 | 3.283 | 125 phút | 10% tách từ train, chia theo nhóm | Thêm 800 ảnh Drinking Waste (chai, lon chụp gần); nhân đôi TACO |
| v7a | YOLO26n | 960 | 80/80 | 5.518 | 217 phút | 10% tách theo nhóm (epoch 62) | Dữ liệu v4 + 3.365 ảnh nhóm tự gắn nhãn; 11 lớp |
| v7b | YOLO26n | 960 | 80/80 | 7.143 | 278 phút | 10% tách theo nhóm (epoch 64) | Như v7a + 1.469 ảnh Roboflow (đầu lọc thuốc lá, rác Việt Nam), batch 12 |
| v7c | YOLO26n | 960 | 80/80 | 5.628 | 220 phút | 10% tách theo nhóm | Như v7b nhưng chỉ giữ 50% ảnh nhóm không có lớp hiếm (bỏ phần lớn ảnh nền trơn) |

"Epoch chạy/đặt" nhỏ hơn số đặt nghĩa là dừng sớm vì điểm trên tập chọn checkpoint không tăng thêm.

![Hình 3. Thành phần dữ liệu train của từng bộ](figures/h3_du_lieu_train.png)

*Hình 3. Số ảnh train theo nguồn. Dữ liệu tăng từ 1.655 ảnh (v1.0) lên 7.143 ảnh (v7b), tức gấp 4,3 lần.*

### 4.3. Mục đích, kết quả và nguyên nhân từng lần

**v1.0 (model gốc, 10/11/2026).**
Train trên ảnh băng chuyền (WaRP) và ảnh rác chụp gần (TACO). Kết quả tốt trên ảnh chụp cận: 11/12 ảnh demo,
98/182 vật chụp cận đúng thùng, không sai thùng. Rất kém ở lề đường: mAP50-95 chỉ 0,067, tìm thấy 19% số vật.
*Nguyên nhân:* dữ liệu train không có ảnh lề đường với vật nhỏ, xa camera.

**v4-640 và v4-960 (12/12).**
Mục tiêu là sửa điểm yếu lề đường: thêm 1.087 ảnh pLitterStreet, bỏ ảnh TACO không rõ giấy phép.
mAP50-95 lề đường tăng từ 0,067 lên 0,164 (640 px) và 0,177 (960 px). Nhưng ảnh demo giảm: còn 7/12 ở 640 px
và 10/12 ở 960 px. v4-960 được đổi làm model demo (ADR D16) rồi quay về v1.0 ngay trong ngày (D17). Lý do: số vật
chụp cận đúng thùng giảm từ 98 xuống 87, số ảnh demo đúng thùng giảm từ 8 xuống 5.
*Nguyên nhân:* cùng kích thước 640 px, v4-640 chỉ khác v1.0 ở dữ liệu, và demo giảm từ 11/12 xuống 7/12. Vậy
nguyên nhân chính là dữ liệu: thêm ảnh lề đường và bớt TACO kéo mô hình về phía vật nhỏ, xa.

**v5a (14/12).**
Train lâu hơn (dừng ở epoch 67/80). mAP50 smoke tăng lên 0,270, lề đường giữ 0,280. Chụp cận giảm
(mAP50-95 0,416), demo 9/12.
*Nguyên nhân:* train lâu hơn làm mô hình khớp hơn với phân bố của tập train (băng chuyền, lề đường), xa hơn với
ảnh chụp cận.

**v5b, YOLO26s (14/12).**
Model lớn hơn cho mAP50-95 cao nhất ở smoke (0,218) và lề đường (0,229). Nhưng chỉ nhận đúng **3/12** ảnh demo.
*Nguyên nhân:* model nhiều tham số hơn học thuộc đặc điểm của dữ liệu train (overfit), tốt nhất ở epoch 19 rồi
giảm. Hai tập test lúc đó không có ảnh chụp cận nên không phát hiện được lỗi này. Đây là lý do nhóm tạo thêm tập
`closeup_test_v1`.

**v6 (16/12).**
Thêm 800 ảnh Drinking Waste (chai, lon chụp gần, nền trơn) để bù phần chụp cận. Đổi cách chọn checkpoint: dùng
10% tách từ train, không dùng tập test smoke nữa. mAP50 chụp cận lên **0,993**, nhưng con số này bị thổi phồng vì
tập `closeup_test_v1` cùng nguồn Drinking Waste. smoke giảm mạnh (mAP50-95 0,128). Demo 9/12, sai ở nắp chai, vòng
nhựa, cốc.
*Nguyên nhân (giả thuyết, chưa kiểm chứng riêng từng yếu tố):* (H1) ảnh chai nền trơn làm lệch ranh giới chai/lon:
v6 nhận lon thành chai 15/54 lần, v5a 6/54; (H2) nhân đôi TACO làm học thuộc 278 ảnh TACO; (H3) bớt 10% train
để chọn checkpoint, cộng dao động do chỉ chạy một seed.

**v7a (16/12).**
Thêm 3.365 ảnh do nhóm tự gắn nhãn (phần lớn là Garbage Dataset, nền trơn) và 2 lớp mới. mAP50-95 chụp cận 0,575
(cao hơn v1.0 0,510), recall lề đường 0,534. Số vật chụp cận đúng thùng cao nhất: 105/182. Nhưng ảnh demo chỉ 7/12,
smoke thấp hơn v1.0 0,026 về mAP50-95 (0,036 về mAP50, D15 chỉ cho phép 0,02).

**v7b (17/12).**
Thêm 1.469 ảnh Roboflow (đầu lọc thuốc lá, rác Việt Nam), batch 12. mAP50-95 cao nhất trong các model YOLO26n ở lề đường
(0,199; chỉ sau v5b dùng YOLO26s) và cao nhất ở chụp cận (0,615, không tính v6 cùng nguồn). Precision chụp cận 0,931. Nhưng recall chụp cận ở ngưỡng 0,25 chỉ
0,522 (v1.0: 0,637), demo 7/12, số vật bỏ sót ở chụp cận tăng từ 28 (v1.0) lên 59.

**v7c (17/12).**
Thí nghiệm kiểm tra giả thuyết "ảnh nền trơn làm model kém": bỏ 1.683 ảnh nhóm nền trơn. Kết quả kém v7b ở cả 3 tập.
Đây là model duy nhất **chỉ sai thùng** (2 vật ở chụp cận). *Kết luận:* giả thuyết không được ủng hộ. Bớt ảnh nền
trơn làm mô hình kém đi, không tốt lên.

**Thử nghiệm thực tế ngày 17/12.** Nhóm chạy song song 4 server (v1.0, v7a, v7b, v7c) và tự chụp vật cận, rõ bằng
điện thoại. Kết luận của nhóm: ba model v7 gần như không nhận ra vật nào, chỉ v1.0 nhận tốt. Quan sát này khớp với
số đo recall ở ngưỡng 0,25 (mục 5). Nhóm quyết định giữ v1.0 làm model demo và chốt model theo mốc 18/12 (ADR D19).

## 5. Bảng điểm tổng hợp

**Bảng 5. mAP50-95 trên 3 tập test đã khóa, kèm CI95 bootstrap**

| Lần | Smoke (824 vật) | Lề đường (193 vật) | Chụp cận (182 vật) |
|---|---|---|---|
| v1.0 | **0,197** [0,149–0,275] | 0,067 [0,050–0,113] | 0,510 [0,469–0,569] |
| v4-640 | 0,166 [0,131–0,227] | 0,164 [0,103–0,287] | chưa đo |
| v4-960 | 0,183 [0,145–0,254] | 0,177 [0,137–0,294] | 0,537 [0,492–0,589] |
| v5a | 0,197 [0,156–0,272] | 0,174 [0,148–0,251] | 0,416 [0,368–0,475] |
| v5b (26s) | **0,218** [0,176–0,285] | **0,229** [0,148–0,363] | 0,344 [0,307–0,405] |
| v6 | 0,128 [0,111–0,175] | 0,165 [0,140–0,227] | 0,820 [0,799–0,842]* |
| v7a | 0,171 [0,142–0,244] | 0,165 [0,142–0,233] | 0,575 [0,531–0,632] |
| v7b | 0,164 [0,133–0,236] | 0,199 [0,161–0,329] | **0,615** [0,567–0,666] |
| v7c | 0,153 [0,128–0,218] | 0,173 [0,147–0,250] | 0,549 [0,495–0,608] |

\* v6 train trên ảnh cùng nguồn với tập chụp cận, nên số này không dùng để so sánh.

![Hình 1. mAP50-95 trên 3 tập test đã khóa](figures/h1_map50_95.png)

*Hình 1. mAP50-95 theo từng tập. Ở smoke, v1.0 (màu xanh) ngang v5a và chỉ sau v5b; ở lề đường, v1.0 thấp nhất.*

**Bảng 6. mAP50, recall và precision ở ngưỡng 0,25 (ngưỡng ứng dụng)**

| Lần | mAP50 smoke | mAP50 lề đường | mAP50 chụp cận | Recall / precision lề đường | Recall / precision chụp cận |
|---|---|---|---|---|---|
| v1.0 | 0,264 | 0,119 | 0,733 | 0,192 / 0,587 | **0,637** / 0,768 |
| v4-640 | 0,221 | 0,271 | chưa đo | 0,394 / 0,585 | chưa đo |
| v4-960 | 0,245 | 0,280 | 0,781 | 0,492 / 0,576 | 0,555 / 0,737 |
| v5a | 0,270 | 0,280 | 0,614 | 0,503 / 0,551 | 0,467 / 0,649 |
| v5b (26s) | 0,295 | 0,351 | 0,519 | 0,456 / 0,512 | 0,462 / 0,627 |
| v6 | 0,179 | 0,271 | 0,993* | 0,528 / 0,505 | 0,956 / 0,978* |
| v7a | 0,228 | 0,273 | 0,826 | **0,534** / 0,512 | 0,632 / 0,767 |
| v7b | 0,222 | 0,335 | 0,845 | 0,528 / 0,551 | 0,522 / **0,931** |
| v7c | 0,211 | 0,278 | 0,753 | 0,528 / 0,531 | 0,385 / 0,843 |

Recall và precision ở đây là tổng trên mọi lớp (micro), tính từ số liệu từng lớp trong scorecard.

![Hình 2. Recall và precision ở ngưỡng 0,25](figures/h2_recall_precision.png)

*Hình 2. Ở lề đường, mọi model sau v1.0 tìm được nhiều vật hơn hẳn (recall 0,39–0,53 so với 0,19). Ở chụp cận,
v7b và v7c chính xác hơn nhưng bỏ sót nhiều hơn v1.0.*

**Bảng 7. Ảnh demo, kết quả theo thùng và tốc độ**

| Lần | Ảnh demo đúng nhóm | Ảnh demo đúng thùng | Chụp cận, 182 vật: đúng / sai / REVIEW / bỏ sót | Lề đường, 182 vật: đúng / sai / REVIEW / bỏ sót | CPU (ms) |
|---|---|---|---|---|---|
| v1.0 | **11/12** | **8** | 98 / 0 / 56 / 28 | 5 / 0 / 43 / 134 | 23 |
| v4-640 | 7/12 | | | | |
| v4-960 | 10/12 | 5 | 87 / 0 / 59 / 36 | 37 / 0 / 72 / 73 | 44 |
| v5a | 9/12 | | | | |
| v5b (26s) | 3/12 | | | | |
| v6 | 9/12 | | | | |
| v7a | 7/12 | 7 | **105** / 0 / 40 / 37 | 42 / 0 / 77 / 63 | 35 |
| v7b | 7/12 | 7 | 97 / 0 / 26 / 59 | **44** / 0 / 72 / 66 | 34 |
| v7c | 7/12 | 7 | 85 / **2** / 29 / 66 | 42 / 0 / 76 / 64 | 32 |

Ô trống: không đo cho lần train đó. Lề đường có 193 vật; 11 vật `other_litter` không có một thùng đúng duy nhất
nên không tính. Số CPU đo trung vị, nhưng v1.0 và v4-960 đo bằng cách khác với ba model v7, nên chỉ dùng để thấy
mọi model đều dưới 100 ms, không dùng để xếp hạng tốc độ.

![Hình 4. Số ảnh demo nhận đúng nhóm](figures/h4_anh_demo.png)

*Hình 4. Chỉ v1.0 (11/12) và v4-960 (10/12) đạt yêu cầu từ 10/12 trở lên.*

![Hình 5. Kết quả theo thùng](figures/h5_ket_qua_thung.png)

*Hình 5. Không model nào chỉ sai thùng, trừ v7c (2 vật). Ở lề đường, v1.0 chỉ đúng thùng 5 vật, các model sau
37–44 vật.*

## 6. Phân tích: vì sao v1.0 vẫn tốt nhất cho demo

Nhìn theo mAP50-95, v7b tốt hơn v1.0 ở hai trên ba tập. Nhưng khi dùng thật, v1.0 nhận tốt hơn. Có bốn nguyên nhân.

1. **Dữ liệu của v1.0 giống ảnh demo nhất.** Ảnh demo là vật chụp gần, rõ. Dữ liệu v1.0 là WaRP và TACO, đều có
   vật chiếm phần lớn khung hình. Các lần sau thêm nhiều ảnh lề đường (vật nhỏ, xa) và ảnh nền trơn từ nguồn khác.
   Bằng chứng rõ nhất: v4-640 cùng kích thước ảnh 640 px với v1.0, chỉ khác dữ liệu, mà demo giảm từ 11/12 xuống 7/12.
2. **mAP và ngưỡng ứng dụng đo hai thứ khác nhau.** mAP lấy trung bình trên mọi ngưỡng tin cậy. Ứng dụng chỉ giữ box
   có độ tin cậy từ 0,25, và Decision Engine chỉ chỉ thùng khi độ tin cậy từ 0,50. v7b xếp hạng box tốt (mAP cao,
   precision 0,93), nhưng recall thấp ở ngưỡng 0,25 cho thấy nhiều vật đúng chỉ có box với độ tin cậy dưới 0,25,
   nên bị bỏ. Kết quả là recall chụp cận chỉ 0,52, và số
   vật bỏ sót gấp đôi v1.0 (59 so với 28).
3. **Nhiều lớp và nhiều nguồn có thể chia nhỏ độ tin cậy** (giả thuyết, chưa đo riêng). v7 có 11 lớp và dữ liệu
   từ nhiều nguồn, mỗi nguồn có quy ước gắn nhãn riêng. Khi các nguồn gọi cùng một kiểu vật bằng nhóm khác nhau, mô
   hình chia xác suất cho nhiều nhóm gần nhau, nên độ tin cậy cao nhất thấp đi.
4. **Thiên lệch do cách chọn ảnh demo.** 12 ảnh demo được chọn lúc v1.0 đang chạy. Nhóm có thể đã vô tình chọn ảnh
   mà v1.0 nhận tốt. Vì vậy 11/12 của v1.0 có thể hơi lạc quan. Thử nghiệm ngày 17/12 dùng ảnh chụp mới, và kết quả
   vẫn nghiêng về v1.0.

Kích thước ảnh 960 px ít có khả năng là nguyên nhân chính, vì v4-960 nhận demo tốt hơn v4-640 (10/12 so với 7/12).

## 7. Ưu điểm và nhược điểm từng model

**Bảng 8. So sánh ưu, nhược điểm**

| Model | Ưu điểm | Nhược điểm | Khi nào nên dùng |
|---|---|---|---|
| MobileNetV3 | Nhẹ, nhanh; khoảng 95% đúng trên test cùng nguồn; độ tin cậy đã hiệu chỉnh | Một nhãn cho cả ảnh; không có box; chỉ có vật liệu, không có loại vật; chưa đo trên ảnh ngoài đời | Phân loại nhanh ảnh có một vật rõ |
| v1.0 | Tốt nhất với ảnh chụp cận: 11/12 demo, recall cận 0,64, 0 sai thùng; nhẹ trên CPU (23 ms, ảnh 640 px) | Rất kém ở lề đường (recall 0,19, 5/182 đúng thùng); dữ liệu nhỏ (1.655 ảnh); file cấu hình train không còn | **Model demo**, người dùng chụp gần từng vật |
| v4-640 | Lề đường tăng mạnh so với v1.0 (mAP50-95 0,067 → 0,164) | Demo chỉ 7/12 | Không dùng; là bằng chứng dữ liệu ảnh hưởng ra sao |
| v4-960 | Cân bằng: demo 10/12, lề đường 0,177, 0 sai thùng | Chỉ đúng thùng ít hơn v1.0 ở ảnh cận (87 so với 98); chọn checkpoint sau khi đã thấy điểm | Phương án dự phòng nếu cần ảnh lề đường |
| v5a | smoke ngang v1.0 (0,197), lề đường 0,174 | Chụp cận giảm (0,416), demo 9/12 | Không dùng |
| v5b (26s) | mAP50-95 cao nhất ở smoke và lề đường | Overfit: demo 3/12, chụp cận thấp nhất (0,344); chậm hơn một chút trên GPU (7,9 so với 7,3 ms) | Không dùng; cho thấy model lớn không tự động tốt hơn |
| v6 | Recall lề đường 0,528 | smoke thấp nhất (0,128); điểm cận cảnh bị thổi phồng vì cùng nguồn | Không dùng |
| v7a | Đúng thùng ảnh cận nhiều nhất (105/182); lề đường 42/182; có thêm lớp xốp, y tế | Demo 7/12; smoke thấp hơn v1.0 | Ứng viên cho chế độ lề đường sau này |
| v7b | mAP50-95 cận cảnh cao nhất (0,615), precision cận 0,93; lề đường tốt nhất (44/182 đúng thùng) | Recall cận thấp (0,52), bỏ sót 59 vật; demo 7/12; thất bại khi người dùng thử | Không dùng cho demo; cần hiệu chỉnh độ tin cậy trên tập sạch trước khi dùng |
| v7c | Tốc độ CPU tương đương | Kém v7b ở mọi tập; **2 vật sai thùng** | Không dùng; là thí nghiệm âm tính |

## 8. Bài học về thu thập dữ liệu

### 8.1. Dữ liệu giống ảnh dùng thật quan trọng hơn số lượng

v7b có 7.143 ảnh train, gấp 4,3 lần v1.0, nhưng demo giảm từ 11/12 xuống 7/12. Mỗi khi thêm một nguồn, mô hình tốt lên
ở kiểu ảnh của nguồn đó và có thể kém đi ở kiểu ảnh khác:

- thêm ảnh lề đường (v4): lề đường tốt lên rõ, chụp cận kém đi;
- thêm ảnh chai, lon nền trơn (v6): chai lon cùng nguồn gần như tuyệt đối, băng chuyền kém đi.

**Đề xuất:** xác định trước người dùng sẽ chụp ảnh thế nào (chụp gần, điện thoại, ánh sáng trong nhà, ngoài
đường Đà Nẵng), rồi thu thập ảnh đúng kiểu đó. Nếu cần nhiều kiểu, hãy cân số ảnh mỗi kiểu, đừng để một nguồn lấn át.

### 8.2. Nhãn phải nhất quán giữa các nguồn

Mỗi bộ dữ liệu công khai định nghĩa lớp hơi khác nhau. Một số lỗi nhóm đã gặp:

- **Gắn nhãn thiếu:** bộ "bottle caps" chỉ khoanh nắp, không khoanh chai. Nếu dùng, mô hình học rằng chai là nền.
  Nhóm đã loại bộ này.
- **Ảnh chất lượng thấp:** khoảng 6.000 ảnh Garbage v34 chụp ở Ấn Độ rất mờ. Người gắn nhãn không nhìn ra vật, và
  225/272 box là cả đống rác gắn chung `other_litter`. Nhóm đã rút bộ này khỏi dữ liệu train.
- **Ảnh đã tăng cường sẵn:** một bộ đầu lọc thuốc lá là ảnh xám đã biến đổi. Nhóm dùng bộ khác.

**Đề xuất:** viết hướng dẫn gắn nhãn chung (lớp nào, khoanh vật bị che thế nào, vật nhỏ đến đâu thì bỏ). Kiểm tra
ngẫu nhiên một mẫu ảnh của mỗi nguồn trước khi nhập.

### 8.3. Tập test phải độc lập với dữ liệu train

- v6 đạt mAP50 0,993 trên tập chụp cận chỉ vì train trên cùng nguồn. Con số này không nói gì về ảnh thật.
- Nhóm dùng dHash (xét cả 4 góc xoay và ảnh lật) để bỏ ảnh gần trùng với mọi tập test và 12 ảnh demo.
- Chia train/val theo nhóm, không chia ngẫu nhiên từng ảnh: WaRP theo camera và khung 1 giờ, pLitterStreet theo
  video, ảnh nhóm theo vật hoặc cảnh. Nếu chia ngẫu nhiên, hai khung hình liền nhau của một video rơi vào cả train
  và val, làm điểm val cao giả.

### 8.4. Tập chọn checkpoint và tập báo cáo phải tách nhau

Từ v1.0 đến v5b, smoke vừa dùng để chọn checkpoint vừa dùng để báo cáo, nên điểm smoke của các lần này hơi lạc
quan. v4-960 cũng được chọn sau khi đã thấy điểm (ADR D14). Từ v6, checkpoint được chọn trên 10% tách từ train.

### 8.5. Phải đánh giá ở đúng điều kiện dùng thật

v5b và v7b là hai ví dụ mAP cao nhưng dùng thật kém. Bộ tiêu chí D15 vì vậy có thêm ảnh demo và kết quả theo thùng ở
đúng ngưỡng ứng dụng. Nhóm cũng không hạ ngưỡng tin cậy để "cứu" v7, vì chưa có tập sạch để chọn ngưỡng. Chọn ngưỡng
trên tập test là dùng tập test để chỉnh model.

### 8.6. Thí nghiệm phải đổi một yếu tố mỗi lần

v6 đổi cùng lúc ba thứ (thêm Drinking Waste, nhân đôi TACO, cách chọn checkpoint). Khi điểm giảm, nhóm không biết
yếu tố nào gây ra. v7c là thí nghiệm tốt hơn: chỉ đổi một yếu tố (bớt ảnh nền trơn) và cho kết luận rõ.
Hạn chế còn lại: mỗi cấu hình chỉ chạy một seed, nên các chênh lệch nhỏ có thể là dao động ngẫu nhiên.
CI95 của nhiều cặp model chồng lên nhau.

### 8.7. Còn thiếu ảnh thật ở Đà Nẵng

Đến nay nhóm chưa có ảnh tự chụp ở Đà Nẵng. Tập `closeup_team_v1` trong kế hoạch D15 vì vậy chưa lập được. Đây là
việc nên làm đầu tiên nếu tiếp tục: chụp vài trăm ảnh bằng điện thoại, gắn nhãn tay, chia 1/3 làm tập test khóa trước
khi train.

## 9. Mô hình phụ: bộ sàng lọc pin

Pin là rác nguy hại, nên nhóm train riêng một bộ phân loại 2 lớp (`yolo26n_cls_multisource_v2`). Ở ngưỡng 0,95,
precision test 0,998 và recall 0,981 (2.404 ảnh train, 646 val, 760 test). Bộ này chạy tách khỏi detector 9 nhóm và
chỉ là thử nghiệm. Kết quả "không phải pin" **không** có nghĩa là vật an toàn.

## 10. Tính năng chụp ảnh bằng điện thoại

### 10.1. Hiện trạng (đã có trong ứng dụng)

- Trang phân loại có nút chụp ảnh. Trên điện thoại, nút này mở thẳng camera sau
  (`<input type="file" accept="image/*" capture="environment">`).
- Trước khi gửi, ảnh được thu nhỏ trên điện thoại về cạnh dài tối đa 1.920 px và nén JPEG chất lượng 0,9, để gửi
  nhanh hơn qua Wi-Fi.
- **Ghép đôi điện thoại với màn hình lớn:** màn hình lớn (`/#/display`) hiện mã QR. Người dùng quét bằng điện thoại,
  chụp ảnh, kết quả hiện đồng thời trên điện thoại và màn hình lớn
  (`/api/pair/sessions/{id}/analyze?source=phone`).
- Mô hình chạy trên laptop làm máy chủ, qua mạng LAN hoặc Tailscale. Không cần Internet và không gửi ảnh ra dịch vụ
  bên ngoài. Máy chủ mã hóa lại ảnh và xóa EXIF, GPS, XMP trước khi lưu (ADR D11).

### 10.2. Đề xuất trình bày trong báo cáo

1. **Sơ đồ kiến trúc:** điện thoại → Wi-Fi/LAN → FastAPI trên laptop → YOLO v1.0 → Decision Engine → kết quả trên
   điện thoại và màn hình lớn.
2. **Chuỗi ảnh chụp màn hình:** quét QR → chụp → kết quả có box và thùng → câu hỏi CONFIRM (ví dụ "vật có sạch
   không?") → kết quả cuối.
3. **Đo độ trễ từ lúc bấm chụp đến lúc thấy kết quả.** Hiện chưa đo. Đề xuất: chụp khoảng 20 ảnh trên 2 điện thoại,
   ghi trung vị và phân vị 90, tách thời gian gửi ảnh và thời gian mô hình chạy. Không đưa con số ước lượng vào báo
   cáo khi chưa đo.
4. **Thử nghiệm với người dùng:** ghi lại buổi thử 17/12 như bằng chứng định tính. Nếu có thời gian, cho 5–10 người
   chụp vật quen thuộc và ghi số lần hệ thống chỉ đúng thùng, sai thùng, hỏi lại. Lưu ảnh (sau khi người chụp đồng ý)
   để làm tập `closeup_team_v1`, không dùng để chỉnh model trước buổi bảo vệ.
5. **Quyền riêng tư:** ảnh chỉ đi trong mạng nội bộ; máy chủ xóa siêu dữ liệu vị trí.
6. **Hạn chế cần nêu thẳng:** điện thoại và laptop phải cùng mạng (hoặc cùng Tailscale); laptop phải bật; tốc độ phụ
   thuộc Wi-Fi.

### 10.3. Hướng phát triển (chưa thực hiện)

- **Chạy mô hình ngay trên điện thoại:** xuất v1.0 sang ONNX hoặc TFLite, lượng tử hóa INT8, chạy bằng ứng dụng gốc
  hoặc onnxruntime-web trong trình duyệt (PWA). Ưu điểm: không cần laptop, dùng được khi không có mạng. Cần đo lại
  độ chính xác sau lượng tử hóa trên các tập đã khóa trước khi dùng.
- **Gợi ý cách chụp ngay trên camera:** khung ngắm, nhắc "đưa vật lại gần" khi vật quá nhỏ. Cách này kéo ảnh người
  dùng về gần kiểu ảnh mà v1.0 nhận tốt.
- **Chế độ chụp lề đường:** dùng model được train thêm ảnh lề đường (hướng v7a, v7b) khi người dùng chụp cảnh rộng.
  Chỉ làm sau khi có tập test ảnh Đà Nẵng và đạt điều kiện D15.

## 11. Hạn chế của các phép đo

- Mỗi cấu hình chỉ train một lần (một seed). Nhiều cặp model có CI95 chồng nhau, nên chỉ kết luận được "không khác
  biệt rõ" ở các cặp đó.
- 12 ảnh demo là mẫu rất nhỏ và được chọn khi v1.0 đang chạy.
- Tập chụp cận chỉ có chai và lon, từ một nguồn; không đại diện cho mọi vật người dùng chụp.
- Số MobileNet là số lưu từ lần huấn luyện trước, chưa đo lại. Tài liệu cũ ghi 713 ảnh test, trong khi file đánh
  giá ghi tổng support 1.988 (bản 6 lớp); nhóm chưa đối chiếu được chênh lệch này.
- Độ trễ CPU của v1.0, v4-960 và ba model v7 đo bằng hai cách khác nhau.
- Chưa có ảnh thật ở Đà Nẵng trong bất kỳ tập test nào.

## 12. Kết luận

1. MobileNetV3 cho độ chính xác khoảng 95% trên dữ liệu cùng nguồn và là bước khởi đầu tốt. Nhóm chuyển sang
   detector vì bài toán chỉ thùng cần tìm từng vật và biết loại vật.
2. Sau 8 lần train thêm, **v1.0 vẫn là model tốt nhất cho cách dùng chính** (chụp cận bằng điện thoại): 11/12 ảnh demo,
   recall chụp cận 0,64, không sai thùng. Các model sau tốt hơn rõ ở lề đường nhưng kém hơn ở chụp cận.
3. Điểm mAP cao (v5b, v7b) không đảm bảo dùng thật tốt. Phải đánh giá ở đúng ngưỡng ứng dụng, bằng ảnh giống ảnh thật,
   và theo kết quả cuối cùng (đúng thùng, sai thùng).
4. Dữ liệu quyết định kết quả nhiều hơn kiến trúc hay số epoch: dữ liệu phải giống ảnh dùng thật, nhãn phải nhất
   quán, tập test phải độc lập.
5. Việc nên làm tiếp: thu thập và gắn nhãn ảnh tự chụp ở Đà Nẵng, lập tập test riêng, rồi mới train lại.
