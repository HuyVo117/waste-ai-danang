# Task 03B — Teacher pilot validation: chờ phê duyệt môi trường

Ngày 10/11/2026. **Chưa chạy Teacher thật: 0 ảnh.** Hoàn tất phần preflight,
chọn mẫu và kiểm pipeline; dừng trước cài/tải/inference theo yêu cầu người dùng.
Không coi Task 03B đã hoàn tất kiểm nghiệm chất lượng Teacher.

## Runtime readiness

- Backend và YOLO venv đều thiếu `transformers`, `safetensors`, `tokenizers`,
  `huggingface_hub`. Backend có Python3.11.9, Torch2.14.1+cu126,
  torchvision0.29.1+cu126, Pillow13.0.0, PyYAML6.0.3, NumPy2.4.6.
- CUDA preflight **available=true**, RTX4050 Laptop, CUDA runtime12.6, driver572.83.
  `nvidia-smi`: total6141 MiB, used0 MiB, free5921 MiB lúc kiểm. Đây là trạng thái
  GPU trước Teacher, **không phải peak VRAM inference**.
- Không có artifact ở `data/teacher_student/teacher_artifacts/grounding_dino_tiny`;
  không thấy Teacher weights tại các roots đã kiểm: `data/teacher_student`,
  `checkpoints`, `models`, user HF hub cache và Torch hub cache. Không phải quét
  toàn bộ ổ đĩa. Không tạo manifest/authorization receipt giả.
- `teacher-status` backend: dependencies_available=false, artifact_verified=false,
  inference_run=false. CLI `propose-local` bị chặn **exit2**, không tạo
  `teacher_predictions.json`, không import model hoặc tải gì.
- CLI trong YOLO venv còn lỗi import `yaml` trước khi tới Teacher status; không
  dùng môi trường đó để chạy pipeline khi chưa bổ sung dependency được duyệt.

Evidence: `logs/task03b/teacher_status_backend.json`, `dependencies_backend.json`,
`cuda_preflight.json`, `gpu_before.csv`, `artifact_preflight_result.json`.

## Pilot và 10 ảnh đã chuẩn bị — không phải ảnh đã inference

Đọc/xác minh toàn bộ 150 item cùng source snapshot3980 file. Fingerprint khớp
`039e46d6b73cbbc18479f1d667af829348110c7e199b695dcfc3be245025654e`.
Giữ nguyên150 pending/0 Teacher/0 approved,1378 box gốc; nguồn80 TACO/55 WaRP/15 Street.
Không dựng lại pilot hoặc đổi train/val/test. Không chọn candidate đang bị audit
chặn do identity/near-cross-split. Điều này không chứng minh hết scene leakage.

| Thứ tự | Ảnh trong training pool | Box gốc | Lý do review |
|---:|---|---:|---|
| 1 | hftaco_1246.jpg | 20 | Nhiều class, cảnh đông, thiếu license reference |
| 2 | hftaco_1107.jpg | 90 | Cảnh rất đông,10 tiny box, thiếu license reference |
| 3 | hftaco_136.jpg | 17 | Cigarette/nhãn khó,1 tiny box |
| 4 | hftaco_460.jpg | 11 | Hai box khác class có IoU0,96378 — nghi xung đột, chưa kết luận sai |
| 5 | warp_POSAD_1_12-Sep_17-02-11.jpg | 12 | Đa class/nguồn/ngày chụp |
| 6 | warp_POSAD_1_11-Sep_18-38-02.jpg | 12 | Khác source group WaRP |
| 7 | warp_POSAD_1_13-Sep_00-27-09.jpg | 11 | Khác source group WaRP |
| 8 | warp_prepared_data_all_MGS-28-Oct_00-17-15.jpg | 6 | Khác domain/source group |
| 9 | street_train_741.jpg | 0 | Negative chưa xác minh, scene group unknown |
| 10 | street_train_712.jpg | 0 | Negative chưa xác minh, scene group unknown |

Tổng10 train-only:4 TACO/4 WaRP/2 Street,179 box gốc, có đủ9 class theo nhãn gốc;
43 bottle_jar,10 can,6 cup,7 carton,13 cap_lid,12 bag_film_wrapper,4 paper,
12 cigarette,72 other_litter. Chất lượng ngữ nghĩa và bỏ sót chưa được xác nhận.
IoU0,96378 trên là **gốc↔gốc**, không phải Teacher↔gốc.

`logs/task03b/validation_plan10.json` lưu IDs/hash ảnh/hash nhãn/provenance/group/
flags/lý do chọn. `human_review_queue.csv` có10 dòng pending; reviewer và thống kê
Teacher để trống. Không sửa issue/status/draft/approval trong workspace150.

## Chất lượng Teacher, FP/FN và đo tài nguyên

- **Chưa có output Teacher**: IoU Teacher↔gốc, disagreement, FP, missed objects,
  latency và peak VRAM đều **chưa đo/null**, không ghi0 như kết quả tốt.
- Sau phê duyệt: batch1, max-edge640 như adapter, FP32 trước, không chạy Student
  song song; đo model-load riêng, warm-up riêng, CUDA synchronize trước/sau timing,
  latency từng ảnh và peak allocated/reserved VRAM. Không cam kết vừa6GB; nếu OOM
  dừng và báo, không tự đổi resolution/CPU mà giấu cấu hình.
- So class/IoU với source bằng QA hiện có; đó là so với annotation chưa được
  nghiệm thu, không tự gọi TP/FP/FN. Cần người kiểm độc lập toàn ảnh để xác nhận
  false positives/missed objects, đặc biệt tiny boxes và negatives chưa xác minh.
- Prompt hiện không có generic `other_litter`:72 box thuộc nhóm này không được
  tính tự động là Teacher miss. Unknown phrase giữ null, không ép9→7/hazard.
- QA hiện dùng best-IoU many-to-one; **không dùng làm precision/recall chuẩn**.
  Cần matching1–1/class-aware trên reference đã được người duyệt nếu tính P/R.
- CLI `propose-local --limit10` chỉ lấy10 item đầu workspace, toàn TACO; **không
  phải batch đa nguồn đã chọn ở trên**. Trước chạy batch này cần bổ sung allowlist
  IDs được validate trong pilot, có tests; không đảo thứ tự/sửa workspace150 để né.
  Timing warm-up/reserved VRAM cũng chưa đầy đủ trong adapter hiện tại.

## Nhu cầu cần phê duyệt — chưa thực hiện

1. Tạo môi trường riêng `experiments/teacher/.venv`, giữ nguyên backend/YOLO venv.
   Bốn package thiếu được đề xuất pin:
   `transformers==4.57.1`, `tokenizers==0.22.1`, `huggingface-hub==0.36.0`,
   `safetensors==0.6.2`. Metadata PyPI xác nhận các version và dependency ranges;
   tổng4 wheel Windows/portable15.551.895 bytes (~15,6MB), **chưa gồm dependency
   bắc cầu hoặc PyTorch/CUDA**. Đây là proposal chưa runtime-test, không phải lock
   đã cài. Khi được duyệt cần resolve/freeze transitive deps và kiểm API adapter.
   Môi trường mới còn cần Torch/torchvision CUDA tương thích, Pillow, PyYAML, NumPy.
   Xác minh phương án tái sử dụng artifact thư viện có sẵn trước; nếu phải tải
   thêm bộ PyTorch/CUDA lớn, báo dung lượng/phương án để duyệt riêng, không tự tải.
2. Tải **chỉ** Grounding DINO-T HF safetensors + config/tokenizer tại revision
   `a2bb814dd30d776dcf7e30523b00659f4f141c71`:
   `model.safetensors`689.359.096 bytes; SHA256
   `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`.
   Cộng7 file nhỏ tổngartifact690.305.545 bytes (~690,3MB/~658,3MiB).
   Không tải `pytorch_model.bin`, SAM/VLM hoặc dataset mới. Tạo receipt từ phê
   duyệt thực, kiểm hash trước local-only inference; không gửi ảnh ra ngoài.
3. Phê duyệt local smoke10 ảnh đã chọn, sau khi có env/artifact hợp lệ. Không phải
   quyền train Student, auto-approve hoặc thay taxonomy/weights đang phục vụ.

Chỉ đọc metadata/tài liệu chính thức qua HTTP trong task này, không tải byte
weights/package và không upload ảnh. Metadata lưu `artifact_metadata_only.json`,
`dependency_plan_metadata.json`. Nguồn:
[HF revision](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71),
[Grounding DINO API](https://huggingface.co/docs/transformers/model_doc/grounding-dino),
[Transformers4.57.1 metadata](https://pypi.org/pypi/transformers/4.57.1/json).
Các pins phụ có source_url/hash/size trong JSON. Model này là ứng viên cho6GB,
khả năng chạy Windows/CUDA và mức dùng thực cần xác minh sau phê duyệt.

## Kết quả test và bước tiếp theo

- `backend/.venv/Scripts/python.exe -m pytest tests/test_teacher_student.py -q`:
  **45 PASS /0 FAIL /0 SKIP**,1 dependency deprecation warning cũ.
- `node --test tests/teacher_review_ui.test.mjs`: **2 PASS /0 FAIL /0 SKIP**.
- Preflight thiếu artifact: exit2 đúng gate, output_exists=false. **Không** tính
  đây là inference PASS hay test model thật. Không chạy lại Task01/02A/02B/02C.
- Source ứng dụng/pipeline, dataset, checkpoint và pilot gốc giữ nguyên; không
  train/install/download/paid API/approve/commit/push. Giữ thay đổi local02C.

**Đề xuất Task03C:** sau phê duyệt, dựng env/artifact đã pin; bổ sung validated ID
selection và đo GPU đầy đủ, smoke1 ảnh trước rồi10 ảnh đã chọn; lưu predictions/
provenance, đối chiếu QA và đưa người dùng review. Hoàn tất phần validation còn
thiếu của03B trước khi cân nhắc mở rộng150 ảnh hoặc train Student.
Tiến trình/bằng chứng: `logs/task03b/PROGRESS.md` và các file cùng thư mục.
