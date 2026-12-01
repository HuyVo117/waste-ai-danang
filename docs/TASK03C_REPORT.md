# Task 03C — Grounding DINO-T runtime và pilot thật

Ngày 10/11/2026. **Runtime đã chạy được trên RTX4050;10 ảnh duy nhất đã inference.**
Chỉ thực hiện phạm vi người dùng duyệt trong Task03C; không train Student.

## 1. Runtime/model và tính cô lập

- Môi trường mới: `experiments/teacher/.venv`, Python3.11.9. Cài đúng
  transformers4.57.1, tokenizers0.22.1, huggingface-hub0.36.0, safetensors0.6.2
  cùng dependency bắc cầu. `pip check`: không lỗi. Freeze thực tế và dependency
  tree: `logs/task03c/teacher_freeze.txt`, `dependency_tree.json`, `pip_install_report.json`.
- Tái sử dụng Torch2.14.1+cu126, torchvision0.29.1+cu126 và dependency closure
  bằng **bản sao file độc lập**, tổng4.308.048.327 bytes. Không link/junction,
  không cho Teacher import trực tiếp từ backend venv, không tải thêm PyTorch/CUDA.
  Giữ freeze của backend/YOLO nguyên vẹn; source ứng dụng không sửa trong03C.
  Receipt sao chép: `local_runtime_reuse.json`. Có một lỗi duplicate LICENSE trong
  RECORD lúc copy ban đầu; đã xử lý duplicate/resume byte-identical, không đổi nguồn.
- Model: `IDEA-Research/grounding-dino-tiny`, revision
  `a2bb814dd30d776dcf7e30523b00659f4f141c71`.
  Weights SHA256 `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`.
  Đã tải đúng8 asset safetensors/config/tokenizer,690.305.545 bytes. Weights khớp
  SHA256 pin;7 file nhỏ khớp Git blob tại revision pin và lưu SHA256 riêng.
  `teacher_artifact.json` ghi phê duyệt thật; không tải bin/pickle/code/model khác.
- Artifact local ở `data/teacher_student/teacher_artifacts/grounding_dino_tiny`;
  `local_files_only=True`, `trust_remote_code=False`, safetensors-only và chặn
  network trong inference. Không gửi ảnh ra ngoài. Download assets là bước riêng
  đã được duyệt; adapter inference không tự download.
- Smoke dùng CUDA, FP32, batch1, max-edge640, box/text thresholds0,25/0,25,
  processor slow, `disable_custom_kernels=True` để dùng các phép toán PyTorch sẵn,
  không build CUDA extension. Cấu hình đầy đủ nằm trong metadata output, không đổi
  config/weights trên đĩa hoặc YOLO phục vụ. Threshold là cấu hình thử nghiệm,
  không phải ngưỡng an toàn hoặc accuracy đã xác nhận.

## 2. Allowlist và inference thực tế

Đã thêm `--allowlist` có kiểm schema/count≤10, selection hash, fingerprint,
membership/train split, hash ảnh/nhãn, nguồn/path và dimensions. Từ chối IDs lặp,
ngoài pilot, dữ liệu đổi hoặc trộn `--limit` với allowlist. Không đảo workspace150.

Lệnh đã chạy, từ root:

```powershell
experiments/teacher/.venv/Scripts/python.exe -m scripts.teacher_student propose-local --workspace data/teacher_student/task03a_pilot150 --artifact data/teacher_student/teacher_artifacts/grounding_dino_tiny --output logs/task03c/teacher_smoke1.json --allowlist logs/task03c/smoke_allowlist1.json --device cuda
experiments/teacher/.venv/Scripts/python.exe -m scripts.teacher_student propose-local --workspace data/teacher_student/task03a_pilot150 --artifact data/teacher_student/teacher_artifacts/grounding_dino_tiny --output logs/task03c/teacher_pilot10.json --allowlist logs/task03b/validation_plan10.json --device cuda
```

Smoke1 thành công15 proposal, sau đó pilot10 thành công99 proposal. Tổng **10 ảnh
duy nhất**, smoke trùng ảnh đầu batch:11 lượt timed +2 warm-up =13 forward passes.
Không chạy ảnh ngoài danh sách hoặc val/test. Không OOM/lỗi inference.

| Ảnh train — tất cả cần người review | Box gốc | Teacher | Unknown | Khác class đã ánh xạ tại IoU≥0,5 |
|---|---:|---:|---:|---:|
| hftaco_1246.jpg | 20 | 15 | 4 | 3 |
| hftaco_1107.jpg | 90 | 8 | 1 | 2 |
| hftaco_136.jpg | 17 | 8 | 2 | 4 |
| hftaco_460.jpg | 11 | 17 | 4 | 9 |
| warp_POSAD_1_12-Sep_17-02-11.jpg | 12 | 13 | 3 | 5 |
| warp_POSAD_1_11-Sep_18-38-02.jpg | 12 | 11 | 2 | 4 |
| warp_POSAD_1_13-Sep_00-27-09.jpg | 11 | 10 | 3 | 1 |
| warp_prepared_data_all_MGS-28-Oct_00-17-15.jpg | 6 | 11 | 2 | 2 |
| street_train_741.jpg | 0 | 3 | 0 | 0 |
| street_train_712.jpg | 0 | 3 | 0 | 0 |

Đây là so với179 annotation gốc **chưa được người nghiệm thu**, không phải bảng
TP/FP/FN hoặc accuracy. Hai ảnh Street nhãn trống vẫn là negative chưa xác minh.

## 3. VRAM và timing đo được

Pilot10 (không gồm Python import/hash kiểm integrity trong latency):

| Phép đo | Giá trị |
|---|---:|
| Nạp processor/model + chuyển CUDA, có synchronize | 1.168,2ms |
| Warm-up đầu tiên, tách khỏi các ảnh timed | 582,7ms |
| Latency/ảnh sau warm-up: median / mean | 165,65 /165,80ms |
| Latency/ảnh: min–max | 145,56–184,00ms |
| Peak CUDA allocated inference | 1.068,25MiB (~1,04GiB) |
| Peak CUDA reserved inference | 1.142MiB (~1,12GiB) |
| Peak lúc nạp: allocated /reserved | 660,02 /672MiB |

Latency gồm decode, preprocess, chuyển device, forward, postprocess; CUDA sync
trước/sau, có forward_time_ms và memory từng ảnh. Không phải benchmark throughput
toàn CLI hoặc cam kết trên ảnh khác. Smoke1 riêng:load1.119,9ms, warm-up1.032,1ms,
timed197,6ms; không trộn số này vào median pilot10. GPU giải phóng sau process;
review UI không giữ model trong VRAM.

## 4. Chất lượng và lỗi cần review

- Best-IoU của99 proposal tới annotation gốc: mean0,5471, median0,7152,
  min0/max0,9865. Đây là QA many-to-one trên source chưa duyệt, **không** có nghĩa
  accuracy54,71% hoặc precision/recall chuẩn.
- 15 agreement candidates;47 disagreement flags gồm30 proposal đã có class và17
  unknown ở vùng chồng cao. Một phần so với nhãn residual `other_litter`; không
  coi mọi bất đồng là Teacher sai hay source sai.
- 21/99 proposal chưa ánh xạ: bottle jar11, wrap2 và các phrase ghép/mảnh token
  khác (`bottleper`, `##per`, `##on`,...). Giữ class_id=null và raw_label/score,
  không tự ép về object class hoặc taxonomy vật liệu.
- 31 **cặp** box có IoU≥0,8, không phải31 vật thể trùng độc lập. Nhiều alias prompt
  sinh proposal gần trùng; chưa tự NMS/xóa proposal sau khi thấy kết quả.
- 73/107 box gốc trong phạm vi prompt chưa có proposal chồng IoU≥0,5; cả11 tiny
  box gốc đều chưa có chồng đạt ngưỡng. Đây là candidate bỏ sót/khác box, **không
  phải FN/recall**, vì source chưa duyệt.72 `other_litter` nằm ngoài prompt cụ thể,
  không được tính vào107 hoặc coi là failure của một class Teacher chưa được hỏi.
- 24 proposal có best-IoU<0,1: có thể source thiếu nhãn hoặc Teacher nhận nhầm.
  Trên street_train_741, film phủ98,5% khung; hai carton phủ~70%, chồng hình bề
  mặt tường trong UI. Đây là ví dụ cần kiểm toàn ảnh, không auto-accept chỉ vì score.
- Cần review cả10, ưu tiên hftaco_1107/hftaco_136 (tiny/dense), hftaco_460
  (source conflict + nhiều box trùng), hai Street (proposal trên ảnh nhãn trống),
  và WaRP (bất đồng class/domain). Hai ảnh TACO còn thiếu license reference.

Chi tiết từng proposal/maxIoU/disagreement/duplicate/coverage/source flags:
`logs/task03c/qa_report.json`; hàng review `human_review_queue.csv`. FP/FN/P/R để
null, không gán0. Human reviewer và approval để trống.

## 5. Review UI và kiểm thử

Đã import bundle10 vào workspace có sẵn bằng CLI `import-teacher`:150 item vẫn
pending,10 có Teacher,0 approved; giữ nguyên original_boxes, source và draft_boxes,
140 item khác không đổi. Bundle archive canonical SHA256
`8de97dcc1553535bbf7ba7aa9b098a665397afc1046a462ab24443acf08ae3b8`.
Output giữ class/raw phrase, raw/clipped boxes, scores, model/artifact identity,
image/label/source hashes, selection, timing và device/VRAM.

Browser thật xác nhận lớp gốc/Teacher, bảng score/IoU,15 proposal ở ảnh đầu;
ảnh Street3 proposal và toggle3→0→3; ảnh chưa chạy vẫn báo chưa có Teacher.
Image/SVG khớp kích thước và sai số scale đo<0,001px. Console0warning/error.
Không click thêm nháp/lưu/approve. Screenshot/DOM/geometry ở `logs/task03c/`.
Chưa browser-test mọi ảnh/Firefox/Safari; không đánh giá chuyên môn thay người.

- Full regression `backend/.venv/Scripts/python.exe -m pytest backend/tests tests -q`:
  **227 PASS /0 FAIL /27 SKIP +4 subtests PASS**,3 warnings cũ. Gồm62 pipeline
  tests (17 mới cho allowlist);27 skip model opt-in/legacy theo cấu hình suite,
  không tính skip đó là Teacher model smoke đã PASS.
- JS review geometry: **2 PASS /0 FAIL /0 SKIP**. `pip check` sạch và runtime import
  AutoProcessor/AutoModel/TorchVision/CUDA đã kiểm trước real smoke.
- Không đổi frontend/backend app; không chạy lại build/lint app không liên quan.
  Không giả weights/output; hai lệnh Teacher thật ở trên là bằng chứng model smoke.

Review phục vụ tại **http://127.0.0.1:8013**, loopback; process mới PID28404 được
giữ để người dùng duyệt. Task03C không start/stop app8000/5173; khi chốt chúng không
listen, không suy từ báo cáo lịch sử rằng còn chạy. Không có Teacher process/GPU
job chạy nền sau inference. Muốn mở lại review sau khi đóng server:

```powershell
backend/.venv/Scripts/python.exe -m scripts.teacher_student serve --workspace data/teacher_student/task03a_pilot150 --port 8013
```

## 6. Kết luận phạm vi và bước tiếp theo

**Chưa nên mở rộng ngay lên150 ảnh.** Runtime/VRAM đủ cho cấu hình10 ảnh này,
nhưng chưa chứng minh cải thiện nhãn hoặc giảm công review. Nên người thật review10,
đo số box thêm/sửa/xóa và thời gian; sau đó task riêng để version prompt/phrase
mapping, xử lý duplicate có giữ raw, thử chiến lược tiny objects và so lại cùng
sample. Mở rộng150 cần yêu cầu mới; không có auto-inference/export/train.

Dataset snapshot/fingerprint train/val/test khớp nguồn, serving weights và app
source không đổi, backend/YOLO freeze khớp trước/sau. Không cloud image/paid API,
dataset download/Student training/approval/export/commit/push/MobileNet restore.
Giữ thay đổi local02C/03B. Evidence `preservation_check.json`, tiến trình
`PROGRESS.md`; file thay đổi03C: adapter/CLI, tests và tài liệu trạng thái/protocol.
