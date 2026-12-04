# Kế hoạch huấn luyện, đánh giá & nghiên cứu mô hình AI phân loại rác (v2)

Dec 1, 2026 · @Huy Võ

## 1. Tóm tắt

Từ 01/12/2026 dự án chỉ đi theo một hướng: **YOLO detector + tầng vật liệu + Decision Engine**. Classifier MobileNet 6 lớp được đưa vào lưu trữ. Việc ưu tiên số 1 là **đóng băng bộ test thật**, chưa phải train lại: chưa có test tin cậy thì không đo được model có tốt lên hay không.

Yêu cầu cốt lõi của đề tài vẫn giữ nguyên: *chụp ảnh → biết vật liệu → được hướng dẫn bỏ thùng nào*. Thứ thay đổi là cách đạt yêu cầu đó: thay vì một classifier cho toàn ảnh, hệ thống phát hiện từng vật thể, suy ra vật liệu, rồi Decision Engine quyết định thùng hoặc chuyển sang trạng thái cần người xác nhận.

**Cập nhật 01/12:** bảo vệ khoảng 26/12/2026, tức còn 25 ngày. Nhóm 3 người, 3 vai trò (tên và phân vai cập nhật ở bản báo cáo cuối). Giảng viên đã đồng ý đổi hướng (ngày: TBD). Train và demo bằng GPU RTX 4050. Bộ test chính chuyển sang **test chéo từ dataset công khai** (mục 5). Ngưỡng chấm đặt theo mức đồ án sinh viên (mục 6).

### Quyết định đề xuất chốt (ghi vào DECISIONS dưới dạng ADR)

| Mã | Quyết định | Thay cho |
| --- | --- | --- |
| D1 | YOLO (Ultralytics) là model phát hiện chính. Classifier MobileNet 6 lớp ngừng phát triển. | ADR MobileNet trong DECISIONS bản tháng 10 |
| D2 | Đầu ra cuối vẫn là 6 lớp vật liệu + thùng rác, đạt được qua tầng vật liệu và Decision Engine. | Mục "6 danh mục rác" của PROJECT\_SPEC (giữ yêu cầu, đổi cách làm) |
| D3 | Không train lại cho đến khi có `test_local_v1` cùng test\_cross\_v1, test\_negative\_v1, test\_hazard\_v1 đã đóng băng bằng SHA-256. | Lộ trình 6 tuần (train ở tuần 3 khi chưa có test) |
| D4 | Hệ thống được phép trả lời "chưa chắc". Trạng thái `CONFIRM` / `REVIEW` là tính năng và được chấm điểm theo coverage–accuracy. | Chấm bằng một chỉ số accuracy duy nhất |
| D5 | Bỏ mục tiêu chung mAP50 ≥ 0,80. Đặt lại mục tiêu theo từng lớp sau khi có baseline trên test thật. | AI\_IMPROVEMENT\_PLAN |
| D6 | Mọi model phải qua scorecard và buổi review trước khi lên web demo. | Chưa có quy trình |

### Trạng thái hiện tại (theo bản rà soát)

| Hạng mục | Hiện trạng | Đánh giá |
| --- | --- | --- |
| Detector | YOLO26n, 9 nhóm vật thể, 30 epoch, mAP50 = 0,26; `paper` recall 5%, `cigarette` 2% | Test chỉ 15 ảnh TACO, nên con số chưa đủ tin cậy để kết luận |
| Pin | Classifier v2: P 99,83% / R 98,13% trên development holdout; Kaggle recall 91% | Holdout đã dùng nhiều lần, không còn khách quan |
| Dữ liệu duyệt | 0 ảnh người duyệt; Teacher mới gợi ý 10 ảnh | Đây là điểm nghẽn chính |
| Bộ test | 15 ảnh TACO, 3 ảnh negative, 0 ảnh Đà Nẵng | Chưa đủ để đánh giá |
| Weights | Chỉ còn 1 bản trong `~/Documents/Codex/.../outputs` | Rủi ro mất toàn bộ |
| Luồng vật liệu → thùng | Chưa nối | Luồng cốt lõi của đề tài chưa chạy bằng AI |

## Bắt đầu ngay: 02–03/12

Hai ngày đầu chỉ làm 3 việc: giữ an toàn weights, chốt taxonomy v2, dựng khung đánh giá. Chưa train gì cả. Đường dẫn trong lệnh là ví dụ, sửa theo repo thật.

### Ngày 02/12

- [ ] *(01/12: xong `models/registry` + bản trên SSD thứ 2 qua `scripts/backup_artifacts.sh`, restore OK; còn Google Drive qua rclone và ổ ngoài)* Backup weights ra 2 nơi và ghi hash: `sha256sum <thư_mục_outputs>/*.pt > weights.sha256`, rồi `rclone copy <thư_mục_outputs> gdrive:waste-ai/models/v1.0 --progress` và chép thêm ra ổ ngoài. Tải ngược 1 file về để thử restore.
- [x] *(01/12)* Kiểm tra GPU: `nvidia-smi` và `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.
- [x] *(01/12)* Đếm số vật thể mỗi lớp trong TACO (script bên dưới), quyết định giữ, gộp hay bỏ từng lớp của taxonomy v2.
- [x] *(01/12)* Ghi `configs/taxonomy_v2.yaml`: ánh xạ lớp TACO và lớp Roboflow sang 11 nhóm.
- [x] *(01/12, ngày giảng viên đồng ý: TBD)* Thêm ADR D1–D6 và D7 (taxonomy v2) vào `DECISIONS`, ghi ngày giảng viên đồng ý.

```python
# count_classes.py — đếm số vật thể theo supercategory trong file COCO của TACO
import json, collections, sys
d = json.load(open(sys.argv[1]))  # ví dụ: data/TACO/annotations.json
sup = {c['id']: c.get('supercategory', c['name']) for c in d['categories']}
cnt = collections.Counter(sup[a['category_id']] for a in d['annotations'])
for name, n in cnt.most_common():
    print(f'{n:6d}  {name}')
```

### Ngày 03/12

- [x] *(01/12)* Chuyển `docs/handover/*` (trừ `AGENT_RULES.md`) sang `docs/archive/mobilenet-v0/`; giữ nguyên `CHATGPT_HANDOVER.md`; cập nhật tham chiếu trong `AGENTS.md`.
- [x] *(01/12; lock lưu ở `eval/locks/` vì `data/` bị ignore)* Dựng `eval/run_eval.py`: kiểm tra hash file `.lock`, chạy val, xuất `scorecard.json`. Chạy thử trên model hiện tại.
- [x] *(02/12; MD5 khớp Zenodo, CC BY 4.0; 200 ảnh từ split test chính thức, seed 42, 477 box gốc; 0 ảnh gần trùng với 19.111 ảnh khác trên máy; `manifests/plastopol_test_cross_sample200_seed42.json`, `docs/provenance/plastopol_test_cross_v1_selection.json`; workspace `plastopol_test_cross_v1` purpose test, chưa chạy Teacher)* Tải PlastOPol, chọn ngẫu nhiên 200 ảnh với seed cố định, ghi danh sách vào manifest, đưa vào hàng đợi Teacher.
- [x] *(01/12, `docs/LABELING_GUIDE.md` bản 1.0)* Viết `LABELING_GUIDE.md` cho 11 nhóm và 6 vật liệu.

```python
# phần lõi của eval/run_eval.py cho detector
from ultralytics import YOLO
m = YOLO('models/registry/detector/v1.0/best.pt')
r = m.val(data='configs/test_cross_v1.yaml', split='test', imgsz=640, batch=16, device=0, plots=True)
print(r.box.map50, r.box.map)  # mAP50, mAP50-95
```

### Xong khi nào (trước 26/12)

- [ ] Scorecard baseline và scorecard model cuối, có khoảng tin cậy, trên các test đã đóng băng.
- [ ] Bảng ablation A0–A2 đủ số; kết luận RQ1–RQ3.
- [ ] Demo chạy đủ các tình huống ở mục 9; có replay và video dự phòng.
- [ ] Model card, `DECISIONS` và `PROJECT_SPEC` khớp với model đang chạy.
- [ ] Chương phương pháp, kết quả, giới hạn và hướng phát triển; slide; đã tập dượt 2 lần.

## 2. Phạm vi: tách dự án cũ khỏi hướng mới

Mọi thứ gắn với MobileNet chuyển vào lưu trữ. Từ đề tài gốc chỉ giữ lại hai thứ: đầu ra 6 lớp vật liệu và luồng hướng dẫn bỏ rác đúng thùng.

### So sánh hai hướng

| Thành phần | Dự án cũ (MobileNet, tháng 10) | Dự án mới (YOLO, từ 10/11) |
| --- | --- | --- |
| Bài toán | Phân loại cả ảnh, giả định mỗi ảnh có 1 vật | Phát hiện nhiều vật thể trong một ảnh, suy ra vật liệu cho từng vật |
| Model | MobileNet classifier 6 lớp (checkpoint đã mất) | YOLO26n 11 nhóm vật thể (taxonomy v2) + classifier vật liệu trên crop + classifier pin |
| Đầu ra | 1 nhãn vật liệu | Danh sách vật thể, mỗi vật có box, vật liệu, thùng, trạng thái |
| Cách chấm | Accuracy | mAP, recall theo lớp, bin accuracy, coverage–accuracy, lỗi nghiêm trọng |
| Môi trường | Windows, PowerShell | Ubuntu, bash |

Lý do đổi, dùng khi hội đồng hỏi: ảnh rác ngoài thực tế thường có nhiều vật và nhiều vật liệu cùng lúc, nên một nhãn cho cả ảnh không chỉ ra được vật nào cần bỏ vào thùng nào.

### Xử lý từng tài liệu

| Tài liệu | Việc cần làm |
| --- | --- |
| `PROJECT_SPEC` | Viết lại phần AI theo tài liệu này. Giữ yêu cầu 6 vật liệu ở đầu ra, bỏ mọi chỗ nhắc MobileNet. |
| `TASKS` | Xóa danh sách cũ, tạo lại theo lộ trình ở mục 10. |
| `DECISIONS` | Thêm ADR D1–D6. Đánh dấu ADR MobileNet là *Superseded by D1*. Sửa `ADR-004` cho khớp với cách backup thực tế. |
| `docs/handover/*` (trừ `AGENT_RULES.md`) | Chuyển sang `docs/archive/mobilenet-v0/`, thêm README một dòng: "Tài liệu lịch sử, không dùng để triển khai". |
| `CHATGPT_HANDOVER`, `docs/handover/AGENT_RULES.md` | Giữ nguyên: `CHATGPT_HANDOVER` chứa trạng thái hướng YOLO (Task 01–03D, PoC embedding), không thuộc thời MobileNet; `AGENT_RULES` vẫn là quy tắc bắt buộc. |
| `KNOWN_ISSUES` | Xóa các mục đã giải quyết (chưa commit, CORS hardcode). |
| `AI_IMPROVEMENT_PLAN` | Thay bằng tài liệu này. |
| `AI_SYSTEM_DESIGN` | Giữ làm thiết kế kỹ thuật của Decision Engine, cập nhật theo mục 3. |
| `HAZARD_ROADMAP_DANANG` | Thành module "Nguy hại". Trong phạm vi bảo vệ: pin (classifier riêng) và rác y tế (một lớp của detector). Phóng xạ chỉ có hướng dẫn trong knowledge base. |
| `LOCAL_SETUP` | Viết lại cho Ubuntu (`.venv/bin/activate`, lệnh bash). |

### Ngoài phạm vi trước buổi bảo vệ

RF-DETR, SAM chạy online, OCR nhãn chai, cảm biến NIR, robot, mở rộng ra Bắc/Nam, nhận diện phóng xạ bằng cảm biến, thuê/triển khai server GPU trên cloud. Các mục này chỉ nêu trong chương "Hướng phát triển".

Train, demo và benchmark **chạy local trên GPU RTX 4050 Laptop của máy cá nhân là TRONG phạm vi** (mục 4, mục 9, cổng G6).

## 3. Kiến trúc hệ thống AI

Luồng cốt lõi có thể chạy lại ngay mà chưa cần train thêm: Tầng 2 bắt đầu bằng bảng ánh xạ nhóm vật thể → vật liệu. Classifier vật liệu chỉ thay vào khi RQ1 cho thấy nó tốt hơn.

&#91;embedded content: kiến trúc AI · 2 tầng + nhánh pin + Decision Engine\]

Nhánh pin chạy song song và có quyền ghi đè kết quả thùng thường. Mọi vật thể đều kết thúc ở một trong 4 trạng thái:

| Trạng thái | Khi nào | Hệ thống làm gì |
| --- | --- | --- |
| `ACCEPT` | Độ tin cậy vật liệu ≥ ngưỡng tự quyết, không có cờ nguy hại | Hiện hướng dẫn bỏ thùng ngay |
| `CONFIRM` | Tầng 2 phân vân giữa 2 vật liệu (ví dụ cốc giấy hay nhựa) | Cho người dùng chọn, ghi lại lựa chọn vào vòng dữ liệu |
| `REVIEW` | Độ tin cậy thấp, ảnh mờ, vật quá nhỏ | Không đưa hướng dẫn chắc chắn; đưa ảnh vào hàng đợi duyệt |
| `HAZARD` | Nhánh pin vượt ngưỡng | Cảnh báo riêng, hướng dẫn điểm thu gom, bỏ qua kết quả thùng thường |

Các ngưỡng chọn trên `val_dev`, không chọn trên test.

### 6 vật liệu và ánh xạ sang thùng

6 vật liệu bám theo các phân nhóm của [Hướng dẫn kỹ thuật phân loại chất thải rắn sinh hoạt (văn bản 9368/BTNMT-KSONMT, 11/2023)](https://cdn.thuvienphapluat.vn/uploads/danluatfile/2023/11/08/cong-van-9368-btnmt-kson-2023-ve-phan-loai-chat-thai-ran-sinh-hoat.pdf), văn bản triển khai 3 nhóm của [Khoản 1 Điều 75 Luật BVMT 2020](https://hethongphapluat.com/luat-bao-ve-moi-truong-2020/khoan-1-dieu-75). Đà Nẵng đặt mục tiêu phân loại tại nguồn trong [Kế hoạch 103/KH-UBND](https://moit.gov.vn/phat-trien-ben-vung/trie-n-khai-phan-loa-i-cha-t-tha-i-ra-n-sinh-hoa-t-ta-i-nguo-n-tren-di-a-ba-n-tha-nh-pho-da-nang.html), nhưng chưa tìm thấy văn bản quy định màu thùng riêng. Vì vậy knowledge base ghi theo hướng dẫn quốc gia.

| Vật liệu | Nhóm theo luật | Phân nhóm 9368 | Ví dụ | Hướng dẫn hiển thị cho người dùng |
| --- | --- | --- | --- | --- |
| Nhựa | 1 · Tái sử dụng, tái chế | 1.2 | Chai, ly, cốc, bao bì nhựa | Tháo nắp, đổ hết nước, nén gọn |
| Giấy & bìa | 1 · Tái sử dụng, tái chế | 1.1 | Ly giấy, hộp, carton, báo | Chỉ khi không nhiễm bẩn; ly giấy đổ nước rồi ép dẹt |
| Kim loại | 1 · Tái sử dụng, tái chế | 1.3 | Lon, hộp nhôm, sắt | Đổ bỏ phần bên trong, thu gọn |
| Thủy tinh | 1 · Tái sử dụng, tái chế | 1.4 | Chai, lọ thủy tinh | Tháo nắp, đổ bỏ, xếp gọn tránh vỡ |
| Thực phẩm | 2 · Chất thải thực phẩm | 2.1–2.2 | Thức ăn thừa, vỏ trái cây | Bỏ riêng vào túi/thùng thực phẩm |
| Còn lại | 3 · Chất thải rắn sinh hoạt khác | 3.3 | Đầu lọc thuốc lá, hộp xốp, giấy ăn đã dùng (cần đối chiếu bản gốc) | Bỏ vào túi/thùng rác khác |
| Pin (nhánh riêng, không thuộc 6 lớp) | 3 · Chất thải rắn sinh hoạt khác | 3.1.3 Chất thải nguy hại | Pin, ắc quy | Giữ nguyên hình dạng, không tháo rời, mang tới điểm thu gom |

Camera không nhìn chắc được giấy hay nhựa có dính thức ăn không. Vì vậy với giấy và cốc, Decision Engine hỏi thêm một câu "Vật có dính thức ăn không?" (trạng thái `CONFIRM`). Trả lời có thì chuyển sang Còn lại.

### Taxonomy v2: 11 nhóm vật thể (đã chốt 01/12, xem `configs/taxonomy_v2.yaml`)

Phải chốt taxonomy trước khi gán nhãn test, vì đổi lớp sau đó là phải gán lại toàn bộ test. 9 nhóm của taxonomy cũ được giữ và điều chỉnh (kể cả carton và rác khác, đã có từ trước); **chỉ 2 nhóm thêm mới là `medical` và `styrofoam`**. `train_v2` dùng toàn bộ 785 ảnh TACO có license: với 309 ảnh TACO hiện có trong train v3, cốc (36), giấy (26) và xốp (38) đều dưới ngưỡng 50 vật thể; với đủ 785 ảnh thì lần lượt là 85, 63 và 80.

Bốn chỗ sửa ánh xạ so với v1 (v1 sẽ cho hướng dẫn sai thùng): `Paper bag` từ túi nhựa sang giấy; `Tissues` từ giấy sang rác khác; `Foam cup` từ cốc sang xốp; `Toilet tube` từ rác khác sang carton.

| # | Nhóm vật thể | Nguồn nhãn train | Vật liệu / luồng | Khi nào `CONFIRM` / `REVIEW` |
| --- | --- | --- | --- | --- |
| 1 | Chai | TACO | Nhựa (mặc định) hoặc Thủy tinh | Tầng 2 nghiêng về thủy tinh hoặc phân vân |
| 2 | Lon | TACO | Kim loại | Độ tin cậy detector thấp |
| 3 | Cốc | TACO | Giấy hoặc Nhựa | Luôn hỏi, trừ khi Tầng 2 chắc chắn |
| 4 | Giấy | TACO | Giấy & bìa | Hỏi có dính thức ăn không |
| 5 | Đầu lọc thuốc lá | TACO | Còn lại | Không |
| 6 | Nắp chai | TACO | Nhựa | Tầng 2 nghiêng về kim loại |
| 7 | Túi & màng nhựa (thay cho "vật liệu nhựa") | TACO | Nhựa | Hỏi có dính thức ăn không |
| 8 | Rác y tế: khẩu trang, găng tay, bơm/kim tiêm (thêm mới) | [Medical Waste trên Roboflow](https://universe.roboflow.com/periysami/medical-waste) (CC BY 4.0) — **bộ classification, không có box**: box phải do Teacher gợi ý và người duyệt; TACO chỉ có 2 găng tay có license | `HAZARD`, nhóm 3.1.1 chất thải nguy hại | Vượt ngưỡng là `HAZARD`; dưới ngưỡng là `REVIEW`, không bao giờ `ACCEPT` |
| 9 | Hộp / cốc / mảnh xốp (thêm mới) | TACO | Còn lại | Không |
| 10 | Hộp & thùng carton | TACO | Giấy & bìa | Hỏi có dính thức ăn không |
| 11 | Rác khác, không rõ loại | TACO + box "litter" của PlastOPol | Không gán vật liệu | Luôn `REVIEW` |

Pin vẫn do classifier riêng xử lý, không thành lớp của detector.

- **Vì sao đổi "vật liệu nhựa" thành "Túi & màng nhựa":** detector học hình dạng vật thể, còn vật liệu là việc của Tầng 2. Một lớp "nhựa" sẽ trùng với chai, cốc, nắp, khiến model bị nhầm lớp. Túi và màng nhựa là loại nhựa chưa có lớp riêng.
- **Vì sao giữ "Rác khác":** vật không thuộc 10 nhóm sẽ vào `REVIEW` thay vì bị ép vào một lớp sai. Lớp này cũng dùng được ngay box 1 lớp của PlastOPol.
- **Rác y tế:** Hướng dẫn 9368 xếp kim tiêm và khẩu trang nhiễm khuẩn vào 3.1.1. Bộ Roboflow có thêm lớp "medicine"; bỏ lớp này khi gộp dữ liệu vì nó không nằm trong danh mục 3.1.1. Ảnh Roboflow thường chụp trên nền sạch, khác ảnh rác ngoài đường, nên cần đo riêng recall rác y tế trên ảnh ngoài trời. **Rủi ro domain gap (ADR D7):** model có thể đạt điểm cao trên ảnh Roboflow nhưng bỏ sót rác y tế ngoài trời. Vì vậy `test_hazard_v1` bắt buộc có ≥ 30 ảnh rác y tế **thực địa ngoài trời**, từ nguồn khác nguồn train; không đủ thì không báo cáo năng lực phát hiện rác y tế. Bộ Roboflow có ảnh augmentation (cùng ảnh gốc, hậu tố `.rf.*`), nên phải gom theo ảnh gốc trước khi chia split.
- **Phóng xạ không phải lớp của detector:** camera chỉ thấy hình dạng, không đo được phóng xạ. Một lớp gần như không có ảnh sẽ có AP = 0 và kéo mAP chung xuống. Web có nút "Tôi nghi vật này có phóng xạ", dẫn tới hướng dẫn trong knowledge base: không chạm, không bỏ vào thùng, báo cơ quan chức năng địa phương. Phát hiện phóng xạ bằng cảm biến đưa vào hướng phát triển.
- **Kiểm tra trước khi chốt:** chạy script đếm số vật thể theo từng lớp trong dữ liệu train. Lớp nào dưới khoảng 50 vật thể (ngưỡng kinh nghiệm, không phải chuẩn) thì gộp vào "Rác khác" hoặc bỏ. mAP báo cáo chỉ tính trên các lớp có ít nhất 10 vật thể trong test; lớp ít hơn thì báo cáo riêng.

## 4. Tech stack

Giữ những gì đã chạy (API, UI, kiểm tra hash, pipeline Teacher). Chỉ thêm công cụ khi nó giải quyết một khoảng trống cụ thể.

| Tầng | Công cụ | Vai trò / ghi chú |
| --- | --- | --- |
| Detector | Ultralytics YOLO26n (baseline); so sánh YOLO26s, YOLO11n | Train trên GPU RTX 4050 (6 GB VRAM), bật AMP, để batch tự động (batch=-1); imgsz 1280 cần batch nhỏ. License AGPL-3.0: repo public phải giữ LICENSE và ghi nguồn. |
| Vật thể nhỏ | `imgsz` 960/1280; SAHI (suy luận chia ô) | Chỉ dùng khi thí nghiệm RQ4 cho thấy lợi về recall đáng giá so với chi phí latency. |
| Tầng vật liệu | (a) Bảng ánh xạ nhóm → vật liệu; (b) DINOv2 ViT-S/14 trích đặc trưng + logistic regression; (c) EfficientNet-B0 fine-tune trên crop (qua `timm`) | So sánh trong RQ1. Ít dữ liệu thì (b) thường là điểm bắt đầu hợp lý vì không cần fine-tune backbone. |
| Nguy hại (pin) | Classifier pin v2 (giữ nguyên); DINOv2 kNN để thử nghiệm | Chỉ đánh giá lại trên `test_hazard_v1` độc lập. |
| Decision Engine | Python thuần, luật + ngưỡng đã hiệu chỉnh (temperature scaling) | Có unit test cho từng luật. |
| Knowledge base | File YAML/JSON: vật liệu → thùng → hướng dẫn | Đối chiếu với 3 nhóm của Khoản 1 Điều 75 Luật BVMT 2020 và quy định của Đà Nẵng. |
| Gán nhãn & duyệt | Giao diện duyệt của pipeline Teacher hiện có. Nếu thiếu chức năng duyệt chéo: CVAT **hoặc** Label Studio (chọn một) | Xuất COCO/YOLO format. |
| Phân tích lỗi | FiftyOne (tùy chọn) | Xem FP/FN theo lớp, lọc theo kích thước box. |
| Quản lý dữ liệu | Manifest CSV (`path, sha256, split, source, license, session_id`) + file `.lock` cho test; dedupe bằng hash hiện có | Không cần DVC ở quy mô này. |
| Theo dõi thí nghiệm | `experiments/registry.csv` + experiment card markdown; MLflow local nếu nhóm muốn giao diện | Mỗi run gắn với hash dữ liệu và commit code. |
| Đánh giá | Script `eval/run_eval.py`: Ultralytics val/pycocotools + bootstrap bằng NumPy, xuất `scorecard.json` | Một lệnh duy nhất cho mọi test set. |
| Backup | `rclone` → Google Drive + ổ cứng ngoài | Quy tắc 3-2-1, thử restore mỗi tuần. |
| Backend & web | API và UI hiện có; thêm `/predict`, `/models`, `/metrics` | Demo chạy trên GPU của laptop, có cờ chuyển sang CPU khi GPU lỗi. |
| Môi trường | Ubuntu + NVIDIA driver/CUDA, Python venv, `requirements.lock` cố định phiên bản | Ghi phiên bản Ultralytics, torch, CUDA vào model card. RAM 16 GB: dùng cache='disk' và workers 4–6 để tránh hết RAM. |

## 5. Dữ liệu và quy trình duyệt nhãn

Bộ test chính là `test_cross_v1`: ảnh từ một dataset công khai khác nguồn với TACO, gán lại theo 11 nhóm của taxonomy v2 và 6 vật liệu. Quy mô trong bảng tính cho 1 người làm trong tuần đầu. Các tập test phải đóng băng trước 07/12.

| Tập | Mục đích | Nguồn | Quy mô | Được dùng để |
| --- | --- | --- | --- | --- |
| `train_v2` | Huấn luyện | TACO + ảnh Teacher đã qua người duyệt + ảnh rác y tế từ Roboflow (bỏ lớp medicine) | ≥ 500 ảnh đã duyệt | Train |
| `val_dev` | Chọn epoch, ngưỡng, so sánh nhanh | Tách từ train theo nguồn/phiên | 15–20% của train | Mọi việc tinh chỉnh |
| `test_cross_v1` | Đánh giá chính: model có dùng được trên ảnh nguồn khác không | [PlastOPol](https://zenodo.org/records/5829156): 2.418 ảnh rác ngoài trời, box 1 lớp "litter", license CC BY; gán lại 11 nhóm + vật liệu | 150–200 ảnh | Chỉ báo cáo |
| `test_local_v1` | Kiểm chứng tại Đà Nẵng | Tự chụp bằng điện thoại theo `DANANG_CAPTURE_PROTOCOL` | 60 tối thiểu (1–2 buổi), 100 nếu kịp | Chỉ báo cáo |
| `test_negative_v1` | Đo báo nhầm | Tự chụp đường, bàn, sàn không có rác | 100 (khoảng 30 phút chụp) | Chỉ báo cáo |
| `test_hazard_v1` | Đo recall pin độc lập | Nguồn khác nguồn train v2 và bộ Kaggle đã đo, cộng ảnh tự chụp; thêm vật dễ nhầm (nút áo, đồng xu, nắp kim loại) | ≥ 50 ảnh có pin, ≥ 100 ảnh không pin; ≥ 30 ảnh rác y tế ngoài trời từ nguồn khác nguồn train | Chỉ báo cáo |
| `test_taco_public` | So sánh với các nghiên cứu khác | Split TACO giữ riêng | Giữ nguyên | Chỉ báo cáo |

Không dùng [SALSA](https://www.github.com/alinacherkas/salsa) làm test vì nó chứa ảnh lấy từ TACO, sẽ rò rỉ sang train. [Drinking Waste Classification](https://github.com/AgaMiko/waste-datasets-review) chụp trên nền trơn nên quá dễ để làm test; chỉ dùng bổ sung train cho chai và lon nếu thiếu. Nếu không có `test_local_v1`, báo cáo chỉ được nói về "ảnh ngoài nguồn train", không được kết luận về Đà Nẵng.

Dataset trên Roboflow thường được sao chép từ project này sang project khác. Vì vậy phải chạy dedupe bằng hash giữa mọi nguồn train và mọi tập test, kể cả khi hai bộ có tên khác nhau.

Holdout pin cũ đã dùng nhiều lần, từ nay chỉ coi là một phần của `val_dev`.

### Quy tắc đóng băng test

1. Chia theo phiên chụp hoặc địa điểm, không chia theo từng ảnh. Hai ảnh chụp cùng một đống rác không được nằm ở hai tập khác nhau.
2. Chạy dedupe chéo train–test bằng perceptual hash. Điều kiện đóng băng: 0 cặp trùng.
3. Ghi manifest kèm SHA-256, commit file `test_local_v1.lock`. Script đánh giá từ chối chạy nếu hash lệch.
4. Được xem lỗi trên test để viết báo cáo, nhưng không được chỉnh ngưỡng, siêu tham số hay chọn model theo test. Mọi tinh chỉnh làm trên `val_dev`.
5. Muốn mở rộng test thì tạo phiên bản mới (`v2`), không sửa `v1`. Báo cáo luôn ghi rõ đã dùng phiên bản nào.

### Quy trình gán nhãn (Teacher gợi ý, người duyệt)

1. Viết `LABELING_GUIDE.md` trước khi duyệt ảnh đầu tiên: định nghĩa 11 nhóm vật thể của taxonomy v2 và 6 vật liệu, mỗi lớp có ảnh ví dụ đúng và sai; box ôm sát vật; vật bị che quá nửa vẫn gán nếu nhận ra được; vật quá nhỏ để nhận ra thì đánh dấu vùng bỏ qua.
2. Mỗi box có hai nhãn: nhóm vật thể (cho detector) và vật liệu (cho tầng vật liệu). Thiếu nhãn vật liệu thì không làm được RQ1.
3. Teacher gợi ý box và nhãn. Người duyệt chọn Chấp nhận / Sửa / Xóa / Thêm, hệ thống ghi lại thời gian duyệt mỗi ảnh.
4. Vì nhân lực hạn chế: tự duyệt lại 30 ảnh test sau ít nhất 3 ngày (đồng thuận với chính mình), và nhờ 1 thành viên duyệt độc lập 30 ảnh test, khoảng 1 giờ (đồng thuận giữa 2 người). Box khớp khi IoU ≥ 0,5 và cùng lớp; nhãn vật liệu tính Cohen's κ. Nếu κ < 0,6 thì sửa guide rồi duyệt lại.
5. Ghi lại tỉ lệ chấp nhận gợi ý của Teacher và số phút/ảnh. Đây là dữ liệu cho RQ5.

Ước tính công sức (chưa đo thật): 500 ảnh train + khoảng 350 ảnh test, 1–2 phút/ảnh, là khoảng 14–28 giờ duyệt. Đây là việc tốn thời gian nhất trong 25 ngày. Đo tốc độ thật sau 50 ảnh đầu; nếu chậm hơn, giảm `train_v2` trước, giữ nguyên các tập test.

## 6. Đánh giá và chấm điểm model

Model được chấm ở 4 cấp và chỉ lên demo khi đạt mức **Đạt** ở cả 7 cổng (G0–G6). Ngưỡng đặt theo mức hợp lý cho một đồ án sinh viên làm trong 4 tuần, chia 2 mức: **Đạt** là tối thiểu để demo, **Mục tiêu** là mức để báo cáo là tốt. Mọi con số kèm khoảng tin cậy 95%. Chốt các ngưỡng này trước khi train v2 và không sửa sau khi đã thấy kết quả.

### Bốn cấp chỉ số

| Cấp | Đo gì | Chỉ số | Tập dùng |
| --- | --- | --- | --- |
| 1. Detector | Tìm đúng vật thể | mAP50, mAP50-95; AP50 và recall theo lớp; recall vật nhỏ (box < 32×32 px theo quy ước COCO); số báo nhầm/ảnh | `test_local`, `test_negative`, `test_taco_public` |
| 2. Vật liệu & thùng | Suy đúng vật liệu và thùng | Macro-F1 trên 6 vật liệu (xét trên box đã khớp đúng); bin accuracy tính từ đầu đến cuối; ma trận nhầm | `test_local` |
| 3. Nguy hại | Không bỏ sót pin | Recall (ưu tiên), precision, tỉ lệ bỏ sót | `test_hazard` |
| 4. Hệ thống | Quyết định cuối có đáng tin không | Coverage (tỉ lệ vật thể được tự quyết `ACCEPT`); accuracy trên phần tự quyết; tỉ lệ lỗi nghiêm trọng; ECE (độ hiệu chỉnh); latency p50/p95 trên CPU | Tất cả |

**Lỗi nghiêm trọng** gồm: pin hoặc vật nguy hại bị xếp vào thùng thường với trạng thái `ACCEPT`; vật không tái chế được bỏ vào thùng tái chế với độ tin cậy cao. Lỗi rơi vào `REVIEW` không tính là lỗi nghiêm trọng.

### Scorecard và cổng chất lượng

| Cổng | Kiểm tra | Đạt (bắt buộc để demo) | Mục tiêu |
| --- | --- | --- | --- |
| G0 Toàn vẹn dữ liệu | Hash test khớp file `.lock`; 0 ảnh trùng giữa train và test | Đạt | Đạt |
| G1 Không thụt lùi | So với baseline đo ngày 08–10/12 trên cùng test | Không giảm vượt quá khoảng tin cậy | Tăng có ý nghĩa thống kê ở ít nhất 1 chỉ số chính |
| G2 An toàn pin | Recall pin trên `test_hazard_v1` | ≥ 0,90 | ≥ 0,95 |
| G3 Báo nhầm | Số vật báo nhầm/ảnh trên `test_negative_v1` | ≤ 0,30 | ≤ 0,10 |
| G4 Lỗi nghiêm trọng | Tỉ lệ trên tổng vật thể | ≤ 3% | ≤ 1% |
| G5 Tự quyết đáng tin | Accuracy trên phần `ACCEPT` | ≥ 85% khi coverage ≥ 40% | ≥ 90% khi coverage ≥ 60% |
| G6 Tốc độ | p95 latency cả pipeline trên laptop RTX 4050 | GPU ≤ 0,5 s/ảnh; CPU dự phòng ≤ 3 s/ảnh | GPU ≤ 0,2 s/ảnh |
| Tham khảo (không chặn demo) | Recall rác y tế; mAP50 và bin accuracy trên `test_cross_v1` | mAP50 ≥ 0,30; bin accuracy ≥ 70% | mAP50 ≥ 0,45; bin accuracy ≥ 80% |

Ngưỡng mAP50 và bin accuracy là ước lượng của tui, dựa trên baseline mAP50 = 0,26 đo trên 15 ảnh. Số này chưa đáng tin, nên có thể chỉnh lại một lần sau khi đo baseline chính thức (08–10/12), trước khi train v2.

### Điểm tổng hợp để xếp hạng các phiên bản

Chỉ tính cho model đã qua G0–G6. Điểm này dùng để so các phiên bản với nhau, không thay thế các cổng. Trọng số phải chốt trước khi chạy thí nghiệm để tránh chọn trọng số có lợi cho model mình thích.

```latex
S = 100 \times \left( 0.35\,\mathrm{BinAcc} + 0.20\,\mathrm{mAP50}_{\mathrm{local}} + 0.20\,\mathrm{Recall}_{\mathrm{pin}} + 0.15\,\mathrm{Cov}_{@90} + 0.10\,\bigl(1 - \min(\mathrm{FP}_{\mathrm{neg}}, 1)\bigr) \right)
```

`Cov@90` là tỉ lệ vật thể hệ thống được tự quyết trong khi accuracy trên phần đó vẫn ≥ 90%. `FP_neg` là số báo nhầm/ảnh trên `test_negative`.

Thang nội bộ để theo dõi tiến độ (tự đặt, không phải thang điểm của khoa): S dưới 50 là chưa sẵn sàng; 50–65 đạt yêu cầu demo; 65–80 khá; từ 80 là tốt. Model vừa đủ mức Đạt ở mọi chỉ số cho khoảng 61 điểm; đạt đúng Mục tiêu cho khoảng 74 điểm.

### Quy tắc thống kê

- Khoảng tin cậy 95% bằng bootstrap 1.000 lần, lấy mẫu theo ảnh. Tỉ lệ như recall pin dùng khoảng Wilson.
- So hai model trên cùng test dùng paired bootstrap. Chênh lệch nằm trong khoảng tin cậy thì ghi là "không khác biệt", không ghi là "tốt hơn".
- Cấu hình cuối và các so sánh chính chạy 3 seed, báo cáo mean ± std.
- Test 150–300 ảnh cho khoảng tin cậy khá rộng, nên chênh lệch vài điểm phần trăm thường chưa đủ để kết luận. Đây là lý do cần tăng số ảnh test nếu có thể.

## 7. Quy trình review, kiểm thử và phát hành

Mỗi model đi qua 8 bước, từ lúc đề xuất thí nghiệm tới lúc lên demo. Test chính thức chỉ chạy một lần cho mỗi ứng viên, sau khi đã chọn xong trên `val_dev`.

1. **Đề xuất thí nghiệm.** Viết experiment card (mẫu ở phụ lục): giả thuyết, biến duy nhất được đổi, phiên bản dữ liệu, seed. Tự rà 3 câu trước khi chạy: chỉ đổi đúng một biến chưa, dữ liệu đúng phiên bản chưa, đã ghi seed chưa.
2. **Train.** Lưu config, commit code, hash dữ liệu vào `experiments/registry.csv`.
3. **Chọn ứng viên trên `val_dev`.** Chọn epoch, ngưỡng confidence, temperature cho hiệu chỉnh.
4. **Đánh giá chính thức.** Chạy `eval/run_eval.py` trên mọi test set, xuất `scorecard.json` kèm khoảng tin cậy.
5. **Tự review model (30 phút).** Xem scorecard, so với bản đang chạy, xem 20 ảnh báo nhầm và 20 ảnh bỏ sót, xếp lỗi theo bảng phân loại bên dưới. Gửi scorecard cho giảng viên ở 2 mốc: baseline (10/12) và model freeze (18/12).
6. **Quyết định.** Một trong ba: *Promote* (đưa lên demo), *Reject*, hoặc *Cần thêm dữ liệu*. Ghi thành một mục `MLR-xxx` trong DECISIONS.
7. **Đóng gói và backup.** Lưu vào `models/registry/<task>/<version>/` gồm weights, `sha256.txt`, `model_card.md`, `metrics.json`, config. Đồng bộ ra 2 nơi và thử restore.
8. **Cập nhật demo.** Chạy regression test (bên dưới), đạt mới thay model trên web.

### Phân loại lỗi khi review

| Loại lỗi | Dấu hiệu | Hành động thường gặp |
| --- | --- | --- |
| Vật nhỏ | Box < 32×32 px bị bỏ sót | Thử `imgsz` lớn hơn hoặc chia ô (RQ4) |
| Bị che / chồng lên nhau | Một box ôm 2 vật, hoặc sót vật phía sau | Bổ sung ảnh đống rác lộn xộn |
| Ánh sáng / mờ | Ảnh tối, rung, chói | Chụp thêm, thêm augmentation; cân nhắc cổng kiểm tra chất lượng ảnh |
| Nhầm lớp gần nhau | Cốc giấy ↔ cốc nhựa, nắp ↔ đồng xu | Thêm ví dụ khó, xem lại guide |
| Nền gây nhiễu | Lá, đá, vạch kẻ đường bị báo là rác | Tăng ảnh negative trong train |
| Lỗi nhãn | Model đúng, nhãn sai | Sửa nhãn, ghi lại; nếu ở test thì tạo phiên bản test mới |

Đếm số lỗi theo từng loại ở mỗi buổi review. Loại nhiều nhất quyết định đợt thu thập dữ liệu tiếp theo.

### Kiểm thử phần mềm

| Loại test | Nội dung | Khi nào chạy |
| --- | --- | --- |
| Unit test Decision Engine | Mỗi luật có test riêng, ví dụ: pin vượt ngưỡng thì luôn ra `HAZARD`, bất kể detector nói gì | Mỗi commit |
| Golden set | 30 ảnh có kết quả mong đợi (trạng thái, thùng); khác kết quả là báo lỗi | Trước mỗi lần cập nhật demo |
| API contract | Kiểm tra JSON trả về đúng schema | Mỗi commit |
| Hiệu năng | 50 ảnh, đo p50/p95 latency trên laptop demo | Mỗi lần đổi model |
| Toàn vẹn model | Server kiểm tra SHA-256 của weights khi khởi động (đã có) | Mỗi lần khởi động |

## 8. Hướng nghiên cứu

Đề tài có 3 đóng góp có thể bảo vệ được, kể cả khi mAP tuyệt đối chưa cao: (1) một bộ test ảnh rác Đà Nẵng có kiểm soát; (2) pipeline hai tầng có cơ chế từ chối quyết định khi không chắc; (3) phân tích thực nghiệm về khoảng cách giữa dữ liệu công khai (TACO) và ảnh địa phương.

### Câu hỏi nghiên cứu

| Mã | Câu hỏi | Thí nghiệm | Chỉ số chính | Mức ưu tiên |
| --- | --- | --- | --- | --- |
| RQ1 | Suy vật liệu bằng bảng ánh xạ từ nhóm vật thể, hay bằng classifier trên crop, thì ra thùng đúng hơn? | 2 cấu hình: bảng ánh xạ vs DINOv2 + logistic regression. Bỏ EfficientNet vì không đủ thời gian | Bin accuracy, macro-F1 vật liệu, latency | Bắt buộc |
| RQ2 | Model train trên TACO giảm bao nhiêu khi gặp ảnh nguồn khác, và 500 ảnh đã duyệt thu hẹp được bao nhiêu? | So baseline và model v2 trên `test_taco_public`, `test_cross_v1`, `test_local_v1` | mAP50, bin accuracy trên từng test | Bắt buộc |
| RQ3 | Cơ chế `REVIEW` với ngưỡng đã hiệu chỉnh giảm lỗi nghiêm trọng bao nhiêu, và đổi lại mất bao nhiêu coverage? | Đường risk–coverage, trước và sau temperature scaling | AURC, lỗi nghiêm trọng tại coverage 40/60%, ECE | Bắt buộc |
| RQ4–RQ6 | Vật nhỏ (imgsz/chia ô), hiệu quả Teacher–Student, kết hợp classifier pin + DINOv2 kNN | Không làm trước bảo vệ | — | Hướng phát triển |

Nếu thời gian ngắn, chỉ làm RQ1–RQ3. Ba câu này đủ cho một chương kết quả hoàn chỉnh.

### Nguyên tắc thí nghiệm

- Mỗi lần chỉ đổi một biến so với baseline cố định (YOLO26n, `imgsz` 640, cùng số epoch và early stopping, cùng dữ liệu).
- So sánh chính chạy 3 seed; báo cáo mean ± std và khoảng tin cậy.
- Ghi cả kết quả âm (cấu hình không giúp gì). Hội đồng thường đánh giá cao việc này hơn một con số đẹp không giải thích được.
- Đầu ra thùng rác đối chiếu với 3 nhóm chất thải rắn sinh hoạt theo [Khoản 1 Điều 75 Luật BVMT 2020](https://hethongphapluat.com/luat-bao-ve-moi-truong-2020/khoan-1-dieu-75): tái sử dụng/tái chế, thực phẩm, khác. 6 vật liệu là lớp chi tiết bên dưới, pin tách thành luồng nguy hại riêng.

### Bảng ablation mẫu cho báo cáo

| Cấu hình | Tầng vật liệu | imgsz | Dữ liệu train | mAP50 cross | mAP50 local | Bin acc | Cov@90 | p95 latency GPU (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 Baseline | Bảng ánh xạ | 640 | TACO |  |  |  |  |  |
| A1 | DINOv2 + logistic | 640 | TACO |  |  |  |  |  |
| A2 | Tốt hơn của A0–A1 | 640 | TACO + 500 ảnh duyệt |  |  |  |  |  |
| A3 (nếu kịp) | Như A2 | 960 | Như A2 |  |  |  |  |  |

### Nâng trần: chỉ làm khi đúng tiến độ

Điều kiện: đến 15/12 đã có model v2 đạt mức Đạt ở G0–G6. Chưa đạt thì bỏ toàn bộ mục này. Làm theo thứ tự N1 → N4; mỗi mục độc lập, dừng lúc nào cũng không ảnh hưởng phần đã xong. Không mục nào được làm trễ mốc model freeze 18/12.

| # | Nâng cấp | Giá trị khi bảo vệ | Công sức ước tính | Cách làm |
| --- | --- | --- | --- | --- |
| N1 | Phân tích lỗi theo kích thước vật và độ sáng | Giải thích bằng số vì sao model sai | 0,5 ngày | Chia box test theo diện tích (nhỏ / vừa / lớn theo quy ước COCO) và theo độ sáng ảnh; báo recall từng nhóm |
| N2 | Tăng tốc suy luận | Bảng đánh đổi tốc độ và độ chính xác | 0,5 ngày | Export ONNX và TensorRT FP16 (`model.export(format='engine', half=True)`); đo lại mAP50 và p95 latency. File engine chỉ chạy trên GPU đã build, nên giữ file `.pt` cho chế độ CPU |
| N3 | Giải thích trực quan trên demo | Hội đồng thấy model dựa vào vùng nào của ảnh | 0,5–1 ngày | Heatmap EigenCAM cho từng box trên trang Phân loại, bật/tắt bằng nút |
| N4 | Một vòng học chủ động (active learning) | Câu hỏi nghiên cứu thứ 4: chọn ảnh model kém chắc để duyệt có hiệu quả hơn chọn ngẫu nhiên không | 2 ngày | Chỉ nếu RQ1–RQ3 xong trước 17/12. Từ phần PlastOPol không thuộc test, chọn 100 ảnh model kém chắc nhất và 100 ảnh ngẫu nhiên; duyệt, train 2 bản, so trên `test_cross_v1` |

Nếu không kịp, các mục N2–N4 vẫn đưa được vào chương hướng phát triển, kèm thiết kế thí nghiệm đã viết sẵn ở đây.

## 9. Web demo cho buổi bảo vệ

Demo chạy offline trên laptop, có 4 trang và một kịch bản khoảng 6 phút gồm 5 tình huống đã chọn sẵn. Mục tiêu là cho hội đồng thấy cả luồng hoạt động lẫn bằng chứng bằng số, kể cả những chỗ model còn sai.

### Các trang

| Trang | Nội dung | Vai trò khi bảo vệ |
| --- | --- | --- |
| Phân loại | Tải ảnh hoặc dùng camera → box, nhóm vật thể, vật liệu gợi ý, độ tin cậy, trạng thái (`ACCEPT` / `CONFIRM` / `REVIEW` / `HAZARD`), hướng dẫn bỏ thùng; nút xác nhận hoặc sửa; nút "Tôi nghi vật này có phóng xạ" | Chứng minh luồng cốt lõi chạy bằng AI |
| Đánh giá | Scorecard bản hiện tại so với baseline; AP theo lớp; đường risk–coverage; learning curve RQ2 | Trả lời "model tốt đến đâu" bằng số |
| Thư viện lỗi | 20 trường hợp báo nhầm và bỏ sót, mỗi ảnh có ghi chú nguyên nhân | Chủ động nói về giới hạn trước khi bị hỏi |
| Về model | Model card: dữ liệu, phiên bản, hash, giới hạn, license AGPL-3.0 | Minh bạch, có thể kiểm chứng |

### Kịch bản demo

1. Chai nhựa rõ nét → `ACCEPT`, hướng dẫn bỏ thùng tái chế.
2. Cốc không rõ là giấy hay nhựa → `CONFIRM`, người dùng chọn vật liệu, hệ thống đưa hướng dẫn tương ứng.
3. Ảnh có pin hoặc khẩu trang, kim tiêm → `HAZARD`, cảnh báo riêng và hướng dẫn điểm thu gom.
4. Ảnh không có rác → không báo vật nào.
5. Ảnh mờ hoặc vật quá nhỏ → `REVIEW`, giải thích vì sao hệ thống không tự quyết.
6. Chuyển sang trang Đánh giá, trình bày scorecard và một biểu đồ kết quả nghiên cứu.

Ảnh demo lấy từ một tập riêng `demo_set` (10–15 ảnh), không trùng với train. Nói rõ với hội đồng rằng ảnh đã được chọn để minh họa; kết quả đại diện nằm ở trang Đánh giá.

### Phương án dự phòng

- Chạy local trên GPU RTX 4050, có cờ chuyển sang CPU; không phụ thuộc Internet.
- Chế độ *replay*: kết quả đã tính sẵn dạng JSON cho `demo_set`, bật bằng một cờ cấu hình nếu model lỗi. *(05/12: xong — `demo_set/` 10 ảnh, `WASTE_DEMO_REPLAY=1`, tự chuyển replay khi model lỗi.)*
- Video quay màn hình 2 phút chạy đủ 5 tình huống.
- Chép bản replay và video vào USB và Google Drive, để mở được trên máy phòng bảo vệ nếu laptop gặp sự cố.
- Đóng băng model ngày 18/12 và code ngày 22/12. Sau mốc này chỉ sửa lỗi chặn demo.

## 10. Lộ trình 4 tuần (tới 26/12)

Hai mốc không được trễ: **07/12** các tập test đóng băng và **18/12** model đóng băng. Trễ việc nào thì cắt theo quy tắc bên dưới, không dời hai mốc này.

&#91;embedded content: lộ trình 01/12 – 26/12/2026 · 7 giai đoạn, 3 mốc\]

| Giai đoạn | Việc chính | Xong khi |
| --- | --- | --- |
| 0 · 01–03/12 | Chốt taxonomy v2 (đếm số vật thể/lớp); backup 3-2-1; ADR D1–D6 (ghi ngày giảng viên đồng ý); chuyển tài liệu cũ vào archive; kiểm tra CUDA; dựng `eval/run_eval.py`; viết `LABELING_GUIDE` | Restore backup thành công; script eval chạy được trên model hiện tại bằng GPU |
| 1 · 01–07/12 | Lấy 150–200 ảnh PlastOPol, Teacher gợi ý rồi duyệt; chụp negative và ảnh Đà Nẵng; gom ảnh pin; dedupe | Các file `.lock` đã commit |
| 2 · 08–10/12 | Đánh giá chính thức model hiện tại; Decision Engine v1 dùng bảng ánh xạ; nối knowledge base *(05/12: Decision Engine v1 + knowledge base + giao diện demo mới + điện thoại ghép màn hình lớn, `scripts/run_demo.sh`)* | Scorecard baseline gửi giảng viên; demo chạy đủ 5 tình huống |
| 3 · 08–15/12 | Duyệt ≥ 500 ảnh Teacher; train v2 trên GPU; nhờ 1 bạn duyệt 30 ảnh test | Một ứng viên đạt mức Đạt ở G0–G6 |
| 4 · 14–18/12 | RQ1 (bảng ánh xạ vs DINOv2), RQ2 (so 3 test), RQ3 (risk–coverage) | Bảng ablation đủ số; model freeze 18/12 |
| 5 · 19–22/12 | Trang Đánh giá và Thư viện lỗi; replay + video; viết chương phương pháp và kết quả | Golden set pass; code freeze 22/12 |
| 6 · 23–25/12 | Slide; tập dượt ít nhất 2 lần; chuẩn bị câu hỏi hội đồng | Tập dượt đúng thời lượng quy định |

### Khi ngày bảo vệ khác giả định

- **Duyệt ảnh chậm hơn dự kiến:** giảm `train_v2` xuống 300 ảnh; giữ nguyên các tập test.
- **15/12 chưa có model v2 đạt G0–G6:** bỏ train v2. Demo dùng model hiện tại + Decision Engine. Báo cáo trình bày baseline trên test thật, RQ1 và RQ3 trên model hiện tại.
- **Không chụp được ảnh Đà Nẵng:** RQ2 chỉ so `test_taco_public` với `test_cross_v1`; bỏ chữ "Đà Nẵng" khỏi các kết luận.
- **Ngày bảo vệ dời muộn hơn:** giữ hai mốc đóng băng, dùng thời gian dư cho RQ4 hoặc thêm ảnh test (phiên bản `v2`), không dùng để tinh chỉnh theo test.

## 11. Rủi ro và cách giảm

| Rủi ro | Hậu quả | Cách giảm |
| --- | --- | --- |
| Không chụp đủ ảnh địa phương | Không có test tin cậy, mọi kết luận yếu | Test chính lấy từ dataset công khai; tự chụp tối thiểu 60 ảnh tại Đà Nẵng để giữ được kết luận về địa phương |
| Mất weights | Mất toàn bộ kết quả train | Backup 3-2-1 ngay tuần 1, thử restore |
| mAP vẫn thấp sau v2 | Demo kém thuyết phục | Trình bày theo coverage–accuracy và cơ chế `REVIEW`; mục tiêu theo từng lớp; nhấn mạnh đóng góp phương pháp |
| Rò rỉ test vào train | Kết quả ảo, bị hội đồng bắt lỗi | File `.lock`, hash, dedupe chéo, chia theo phiên chụp |
| Nhãn không nhất quán | Model học sai, test sai | `LABELING_GUIDE`, duyệt chéo, đo κ |
| Model pin quá khớp với holdout cũ | Bỏ sót pin ngoài thực tế | Chỉ báo cáo trên `test_hazard_v1` độc lập |
| License AGPL-3.0 | Ràng buộc nếu phát triển thành sản phẩm | Giữ LICENSE và ghi nguồn trong repo; nêu trong model card và báo cáo |
| Demo hỏng hôm bảo vệ | Mất điểm phần trình diễn | Replay, video, laptop dự phòng, đóng băng code |
| Nhân lực hạn chế (nhóm 3 người, 3 vai), còn 25 ngày | Quá tải, trễ mốc; ít kiểm tra chéo | Cắt RQ4–RQ6; giảm train\_v2 trước khi giảm test; nhờ 1 bạn duyệt 30 ảnh test; quy tắc cắt ở mục 10 |
| Hội đồng hỏi "sao bỏ MobileNet" | Thiếu lập luận | ADR D1 ghi rõ lý do; một slide so sánh hai hướng (mục 2) |

## 12. Quyết định đã chốt (01/12) và việc còn mở

| Câu hỏi | Đã chốt | Ảnh hưởng tới kế hoạch |
| --- | --- | --- |
| Ngày bảo vệ | Khoảng 26/12/2026 | Lộ trình rút còn 4 tuần; cắt RQ4–RQ6 (mục 10) |
| Nhân sự | Nhóm 3 người, 3 vai trò; tên và phân vai nhóm tự cập nhật ở bản báo cáo cuối | Không có duyệt chéo hằng ngày: thay bằng tự duyệt lại sau 3 ngày và nhờ 1 bạn duyệt 30 ảnh test |
| Ảnh rác thật | Lấy từ dataset công khai, bổ sung khi cần | Test chính là `test_cross_v1`; vẫn nên tự chụp ≥ 60 ảnh tại Đà Nẵng |
| 6 vật liệu và ánh xạ thùng | Tra theo luật và hướng dẫn kỹ thuật 9368 | Bảng ở mục 3 |
| Trọng số và ngưỡng | Đặt theo mức đồ án sinh viên | Mục 6, hai mức Đạt / Mục tiêu |
| Phần cứng | Ryzen 7 7735HS 8 nhân, RTX 4050 Laptop 6 GB (đã kiểm `nvidia-smi` 01/12), RAM 16 GB DDR5, SSD 1 TB | Train, demo và benchmark chạy local trên GPU này (trong phạm vi), dự phòng CPU; G6 đo trên máy này. Server GPU cloud ngoài phạm vi |
| Giảng viên | Đã đồng ý thay MobileNet bằng YOLO + tầng vật liệu | Ghi ngày đồng ý vào ADR D1 |

### Còn mở

- [x] Chốt taxonomy v2 (11 nhóm, mục 3): chốt 01/12 sau khi đếm số vật thể mỗi lớp (`configs/taxonomy_v2.yaml`).
- [ ] Có tự chụp được ≥ 60 ảnh tại Đà Nẵng trước 07/12 không. Nếu không, bỏ mọi kết luận "tại Đà Nẵng" khỏi báo cáo.
- [ ] Nguồn ảnh pin và ảnh rác y tế ngoài trời cho `test_hazard_v1`, khác nguồn đã dùng để train. *(05/12: đã có ứng viên, `manifests/test_hazard_v1_candidates.json`: 307 ảnh pin + 275 ảnh không pin (132 người xác nhận không có pin, 143 đồng xu/cúc áo/nắp chai) từ Open Images V7 (nhãn người kiểm, CC BY 2.0); 100 ảnh khẩu trang vứt ngoài trời từ MaskNet (MIT, Steyr/Tehran). 0 ảnh trùng với 21.529 ảnh khác trên máy. Còn: người lướt loại ảnh nhập nhằng (điện thoại, khoang máy ô tô) bằng `scripts/review_image_labels.py` rồi khóa bằng `eval/run_hazard_eval.py lock`; MaskNet chỉ có khẩu trang, chưa có găng tay/kim tiêm ngoài trời.)* **Trước 05/12 chưa có.** Nguồn độc lập dự kiến: ảnh tự chụp thực địa, hoặc một bộ mở thứ ba không phải Kaggle Garbage Classification, RecyBat24 hay Roboflow medical-waste (các bộ này đã dùng cho train hoặc phát triển).
- [ ] Màu thùng/túi Đà Nẵng đang dùng ngoài thực tế (chưa tìm thấy văn bản quy định riêng).

## 13. Phụ lục

### Cấu trúc thư mục đề xuất

```
data/
  raw/                     # ảnh gốc, không sửa
  manifests/               # <dataset>_<version>.csv: path, sha256, split, source, license, session_id
  locks/                   # test_cross_v1.lock, test_local_v1.lock, test_negative_v1.lock, test_hazard_v1.lock
experiments/
  registry.csv             # mỗi dòng một run
  cards/EXP-001.md
eval/
  run_eval.py              # đánh giá mọi test set, xuất scorecard.json
  golden_set/              # 30 ảnh + expected.json
models/registry/
  detector/v2.0/           # weights, sha256.txt, model_card.md, metrics.json, config.yaml
  material/v1.0/
  battery/v2.0/
docs/
  AI_PLAN_v2.md            # tài liệu này
  LABELING_GUIDE.md
  archive/mobilenet-v0/
```

### Mẫu experiment card

```markdown
# EXP-00X: <tên ngắn>
- Giả thuyết: <thay đổi X sẽ làm chỉ số Y tăng vì Z>
- Biến thay đổi (chỉ một): <ví dụ imgsz 640 -> 1280>
- Baseline so sánh: <EXP / phiên bản model>
- Dữ liệu: train_v2 (sha256 manifest: ...), val_dev (...)
- Seed: 0, 1, 2 | Commit: <hash>
- Kết quả trên val_dev: ...
- Kết luận: Giữ / Bỏ / Cần thêm dữ liệu
- Người review: <tên>
```

### Mẫu model card

```markdown
# <model> v<x.y>
- Nhiệm vụ: <detector 11 nhóm / vật liệu 6 lớp / pin>
- Kiến trúc & phiên bản thư viện: <YOLO26n, ultralytics x.y, torch x.y>
- Dữ liệu train: <manifest + sha256>; số ảnh; nguồn; license
- Kết quả test (kèm CI 95%): <link scorecard.json>
- Ngưỡng vận hành: confidence ..., temperature ...
- Giới hạn đã biết: <vật nhỏ, ánh sáng yếu, ...>
- Không dùng cho: <rác y tế, phóng xạ, ...>
- License: AGPL-3.0 (Ultralytics)
- SHA-256 weights: ...
```
