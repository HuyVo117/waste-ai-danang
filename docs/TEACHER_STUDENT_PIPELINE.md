# Teacher–Student annotation pipeline — Task 03A

## Phạm vi

`scripts/teacher_student/` là công cụ cục bộ tách khỏi app/API/database sản phẩm.
Không train, tải model/dataset, gọi API ngoài hoặc tự approve. Các task 01/02A/02B
giữ nguyên. Chín object groups phải khớp YAML hiện tại; không đổi taxonomy phục vụ.

```mermaid
flowchart LR
  A[Training pool + fingerprint] --> B[Pilot 150 ảnh]
  B --> C[Teacher local đã smoke 10 - Task 03C]
  C --> D[Import output + hash/version]
  B --> E[Nhãn gốc bất biến]
  D --> F[QA class / IoU / score / geometry]
  E --> F
  F --> G[Người sửa và duyệt toàn ảnh]
  G --> H{Approved + provenance + không issue mở?}
  H -->|Không| I[Draft / Hold / Rejected]
  H -->|Có| J[Export train subset mới]
  J --> K[YOLO Student - cần nhiệm vụ train riêng]
  V[Val/test hiện có chỉ đọc] --> L[Đánh giá đóng băng]
  K --> L
```

Không có Teacher vẫn mở được review nhãn gốc; UI ghi rõ Teacher chưa có, không
vẽ box/score giả. Toàn bộ real pilot hiện pending; không có dữ liệu mới đủ gate training.

## Adapter Teacher local — đã smoke 10 ảnh thật ở Task 03C

`local_teacher.py` có adapter Grounding DINO HF. CLI `teacher-status` chỉ kiểm
dependency; `propose-local` chỉ nạp thư mục local đã pin, `local_files_only=True`,
`trust_remote_code=False`, safetensors-only. Chặn socket connection và bật offline
environment trong process CLI; không có đường download, API cloud hoặc auto-install.
CPU mặc định; CUDA phải chọn rõ. Task03C đã được duyệt và chạy DINO-T thật trong
`experiments/teacher/.venv`, không cài vào backend/YOLO venv. Phép đo và giới hạn:
`TASK03C_REPORT.md`. Unit tests không thay kết quả real-model smoke.

Artifact tương lai phải là folder riêng chứa file thật (không symlink ra ngoài):
`teacher_artifact.json` ghi model_id, revision và authorization_reference thực,
`files` map mọi filename -> SHA-256. Model/revision/weights phải khớp pin trong
`TEACHER_RESEARCH.md`; bắt buộc config.json, model.safetensors,
preprocessor_config.json, tokenizer_config.json và tokenizer.json hoặc vocab.txt.
Chỉ JSON/TXT/safetensors được phép; không `.py`, pickle/bin hoặc file ngoài manifest.
Không tạo artifact/receipt duyệt giả trong Task 03A.

Sau phê duyệt và có artifact thật mới dùng, thay đường dẫn mẫu phù hợp:

```powershell
backend\.venv\Scripts\python.exe -m scripts.teacher_student teacher-status
backend\.venv\Scripts\python.exe -m scripts.teacher_student propose-local --workspace data/teacher_student/task03a_pilot150 --artifact data/teacher_student/teacher_artifacts/grounding_dino_tiny --output data/teacher_student/proposals/dino_smoke_v1.json --limit 5 --device cpu
```

Adapter chỉ lấy IDs train đã vào pilot, giữ hash/snapshot trước và sau, không nạp
Student làm Teacher. Prompt map cụ thể theo `TEACHER_PROMPT.md`; phrase ngoài bảng
giữ unknown. Box được clip vào ảnh có giữ raw_box/box_adjustment; box native
degenerate/outside hoàn toàn lưu riêng rejected_native_proposals, không dùng làm
training label. Lỗi model/output không biến thành kết quả không detection.
Bundle ghi actual score, latency, versions, device và peak CUDA memory nếu dùng GPU;
chưa import hay approve tự động. Output chỉ tạo sau khi mọi inference đã hoàn tất.
Task03A/03B khi thiếu artifact/deps đã bị chặn, không có inference thật. Task03C
đã tạo artifact/runtime theo phê duyệt và smoke1 rồi10 ảnh train-only, import10
chưa duyệt. `teacher-status` chỉ kiểm dependency của interpreter đang dùng; để
xác minh artifact/runtime xem receipt/validate_artifact và raw smoke outputs,
không suy readiness chỉ từ module spec hoặc flag mặc định của lệnh này.

`propose-local --allowlist <JSON>` kiểm schema1,1–10 IDs duy nhất trong pilot,
split train/fingerprint/hash selection, hash ảnh/nhãn, source/path/dimensions.
Không dùng đồng thời `--limit`; prefix limit không thay batch đa nguồn03B.
Task03C dùng `logs/task03b/validation_plan10.json` và smoke allowlist1 riêng;
không sửa/reorder workspace150. Selection hashes và IDs nằm trong metadata.

Adapterv2 ghi model/processor load time, warm-up riêng, CUDA sync quanh timing,
latency/forward time và peak allocated/reserved từng ảnh. Cấu hình FP32/batch1/
max-edge640/disable_custom_kernels/use_fast=false được lưu. OOM dừng, có failure
record khi inference, không tự hạ resolution/đổi CPU hoặc xuất partial bundle.
Đọc report trước diễn giải latency; không phải throughput toàn CLI/accuracy.

## Audit và split isolation

- Quét ảnh/YOLO labels, counts theo class/source/split, SHA file và pixel, source
  hash, grouping cùng nguồn gốc (TACO mirror/reserved cùng namespace), dHash≤8.
- Đối chiếu labels với annotation TACO đã pin và WaRP trong archive; kiểm raw-image
  checksums/cache. “Khớp nguồn” không chứng minh đúng ngữ nghĩa hoặc không bỏ sót.
- Tiny: cạnh<3 px hoặc area<16 px². Extreme: aspect ratio>20 hoặc area>90% ảnh.
  IoU≥0.95 gắn cờ duplicate/conflicting candidate; không tự sửa nhãn.
- dHash là heuristic; không tuyên bố leakage chỉ vì ảnh gần giống. Pilot loại các
  train IDs trùng identity/group qua split và cả near-cross-split candidates để review riêng.
- Snapshot gồm YAML/manifest/metadata và mọi image/label TXT hiện có, cả orphan;
  phát hiện thêm ảnh eval sau audit. Pilot/export từ chối source đổi fingerprint.
- 150 ảnh được chọn có seed 42, quota HF TACO80/WaRP55/Street15, rare-class coverage,
  density/tiny boxes và scene diversity. Đây là heuristic “mẫu khó”, chưa phải
  lỗi đã được Teacher hoặc người xác nhận. Không sửa/re-split file nguồn.

## Thao tác

Chạy từ repo root, venv hiện có. Các output phải mới, không ghi đè workspace/dataset.

```powershell
backend\.venv\Scripts\python.exe -m scripts.teacher_student audit --dataset data/processed/waste_multisource_v3 --repo . --output logs/task03a/dataset_audit_next.json
backend\.venv\Scripts\python.exe -m scripts.teacher_student pilot --audit logs/task03a/dataset_audit_final.json --workspace data/teacher_student/new_pilot150 --count 150 --seed 42
backend\.venv\Scripts\python.exe -m scripts.teacher_student serve --workspace data/teacher_student/task03a_pilot150 --port 8013
```

Pilot **đã có**: `data/teacher_student/task03a_pilot150/`; không chạy lại lệnh pilot
vào đường dẫn đó. Mở `http://127.0.0.1:8013`. Nếu cổng bận kiểm đúng process, không
dừng server lạ. Chỉ bind loopback; không public tool có quyền duyệt hoặc ảnh.

Sau khi có output Teacher thật được phê duyệt:

```powershell
backend\.venv\Scripts\python.exe -m scripts.teacher_student import-teacher --workspace data/teacher_student/task03a_pilot150 --bundle <duong-dan-output-teacher-that.json>
```

Đây là **import JSON local**, không thực hiện inference, không gọi nhà cung cấp.
Mọi batch được validate trước khi đổi item. Bundle lặp bị từ chối; bundle mới
tăng revision, hủy approval và giữ draft của người, không tự thay nhãn người.

## Contract Teacher bundle v1

Top-level: `schema_version=1`, `teacher`, `images[]`; không chứa image binary.

| Field | Yêu cầu |
|---|---|
| teacher | model_id, version thực, run_id, generated_at, producer, adapter_version, prompt_sha256, kind, execution_mode, coordinate_space, is_simulated=false |
| kind | grounding_dino / vlm / sam2_assisted |
| execution_mode=local | artifact_sha256 của artifact local thực (weights hoặc manifest artifact đã xác minh), không dùng hash Student |
| execution_mode=external_api_import | authorization_reference, request_id, response_artifact_sha256 và top-level raw_response JSON khớp canonical hash. Không bịa hash weights kín của API |
| coordinate_space | xyxy_pixels_exif_oriented; native normalized/xywh/crop coords phải được adapter chuyển rõ trước import |
| images entry | image_id trong pilot, image_sha256, split=train, width/height chính xác, proposals[] |
| proposal | proposal_id duy nhất trong ảnh, class_id 0..8 hoặc null, class_name khớp mapping nếu có class_id, raw_label, box=[x1,y1,x2,y2], confidence, confidence_kind |
| confidence_kind | detector_score / self_reported_uncalibrated / not_available; không có score thì confidence=null. Nhãn gốc/human không có score |

Unknown phrase giữ `class_id=null`, không auto ép sang `other_litter`. VLM nên dùng
score=null nếu không có score thực. Hash JSON dùng UTF-8, sort_keys=true,
ensure_ascii=false, separators=(',',':'), không NaN; helper `content_hash` là chuẩn.
Các payload trong pytest là fixture lập trình, không phải kết quả model hoặc
nhãn đã duyệt của pilot. Tool không có nút tạo Teacher giả.

## Review

- Bật/tắt box gốc (xanh), Teacher (cam), draft (xanh lá); chọn box hoặc dòng.
  Gốc và Teacher bất biến, sửa chỉ ở draft. Bảng hiển thị class/score/IoU và QA.
- IoU best-match là heuristic many-to-one: flag disagreement khi IoU≥0.5 nhưng
  khác class, potential missed object khi max IoU<0.1, bbox difference ở giữa.
  Source unmatched có thể do Teacher bỏ sót, không được auto xóa source box.
- Sửa class/tọa độ hoặc kéo thêm box; thêm proposal vào draft là thao tác riêng,
  **chưa duyệt**. Chỉnh sửa được trace origin=human, giữ original_index/proposal_id.
- Mark issues sai class/bỏ sót/box/nguy cơ/provenance; unresolved ngăn approve.
  Resolve phải có note. Kiểm toàn ảnh kể cả ngoài box; ảnh nhãn trống cũng cần xem.
- Class chưa ánh xạ (`null`) được giữ trong draft/hold để không ép đoán nhãn;
  approve/export không chấp nhận unknown và không tự đổi thành other_litter.
- Cần reviewer, checklist toàn ảnh/QA/provenance/nguy cơ và căn cứ quyền sử dụng.
  Với nghi pin/y tế/phóng xạ ngoài scope, ưu tiên hold + người chuyên môn, không
  gán nhãn hazard hay an toàn từ 9 class. Checklist là xác nhận của người, không
  thay chuyên môn hoặc xác minh license tự động.
- Revision CAS chặn stale save; file lock chặn writer cạnh tranh. HMAC local gắn
  approval với source/draft/teacher/review/revision; sửa sau duyệt phải duyệt lại.
  Đây là kiểm tính toàn vẹn trong tool local, không phải chữ ký pháp lý hay hệ
  phân quyền chống người có toàn quyền filesystem/key.
- Không chuyển ảnh khi dirty; lưu nháp/hold hoặc dùng nút tải lại có ghi rõ bỏ
  thay đổi chưa lưu. Không có auto-approval hoặc auto-export.
- Workspace test riêng `logs/task03a/ui_smoke_workspace`, test_only=true: có thể
  sửa nháp để kiểm UI, **không thể approve hoặc export training**.

## Task03D — Suggested và hợp đồng review mới

`postprocess.suggest(record)` tạo view riêng từ raw Teacher đã xác minh;
`teacher-suggestions-v1` lưu raw bundle/proposal hashes, alias rule, settings,
group/candidate IDs và suggestions_sha256. Không ghi Suggested vào raw/dataset.
Alias đầy đủ cùng object group mới được map; token fragments/cross-class phrase
giữ unknown. Class-aware NMS chỉ ẩn candidate có thể khôi phục, không xóa raw.
Xem `TASK03D_REPORT.md` về ngưỡng, kết quả99proposal và11tiny; không chạy Teacher mới.

GET `/api/items` có qa_tags/summary; GET item có suggested/box_changes, không ghi
workspace. UI có layer Suggested, filter ảnh/proposal/tags, Accept/Edit/Reject,
restore và net count/client active time. Default draft vẫn từ original; không
tự thay bằng Suggested. Restore chỉ hiển thị; người dùng phải chọn/lưu nếu dùng.

POST review bổ sung `quality_review`:

- `suggestions_sha256` đúng generation đang hiển thị.
- `decisions`: map mọi raw proposal ID → action pending/accept/edit/reject và note.
  Accept cần class rõ và box đúng Suggested; Reject cần lý do/không giữ linked box;
  Edit trước approve phải có thay đổi thực +note. Kể cả box đang ẩn phải xử lý.
- `active_review_ms`: thời gian client báo trong phiên save,0..1giờ/lần; CAS revision
  ngăn replay cộng hai lần. Tổng thời gian và net delta từ original lưu riêng;
  đây không phải audit thời gian người hoặc benchmark tiết kiệm công gán nhãn.
- `human_confirmed=true` bắt buộc cho approve, cùng reviewer/checklist/rights/issues
  như trước. UI không tự tick. Đây là xác nhận local, không phải xác minh danh tính.

Draft/hold cũ có thể thiếu quality payload, nhưng approve cũ bị chặn có chủ đích;
cần tải UI mới. MAC bao phủ quality metadata và export manifest giữ nó. Không
thay contract/backend API sản phẩm. `test_only` luôn chặn approve/export training.

`evaluate_reviewed`/GET `/api/items/{id}/evaluation?variant=raw|suggested` chỉ tính
matching1–1/class-aware khi có Teacher thật, reference approved/human-confirmed và
MAC hợp lệ. Matching fixed IoU không phải AP/accuracy; cần nêu scope prompt và bias
Teacher-assisted reference khi báo P/R. Hiện0 approved nên không có metrics mới.

## Export và điều kiện train

Sau người kiểm duyệt thực sự, chạy thủ công:

```powershell
backend\.venv\Scripts\python.exe -m scripts.teacher_student export --workspace data/teacher_student/task03a_pilot150 --output data/teacher_student/exports/approved_v1
```

Chỉ copy ảnh train đã approved, tạo nhãn YOLO và export_manifest có provenance,
teacher version/hash, reviewer/revision/dấu duyệt; không copy draft/pending/hold/rejected.
Val/test YAML trỏ read-only tới split nguồn đóng băng; không copy hoặc sửa nhãn eval.
Kiểm snapshot trước và sau export. Nếu lỗi, giữ chứng cứ `EXPORT_INCOMPLETE.json`,
không phát hành dataset.yaml; không tự xóa output của người dùng. Zero approval
thì không tạo output. Không dùng fallback nhãn chưa duyệt để lấp phần train thiếu.

Task 03A **không có lệnh train tự động**. Chỉ train khi: có nhiệm vụ train riêng,
artifact/env được duyệt, labels người duyệt đủ scope, issues/license/leakage được
xử lý, export hoàn chỉnh và fingerprint còn đúng, config/checkpoint/split/seed
được khóa, có baseline/evaluation plan và quota tài nguyên. Không coi pilot này
là đủ nghiệm thu production.

## Thiết kế so sánh Student

- A0: checkpoint hiện tại `yolo26n_multisource30_v1`, SHA
  `dc8f481be1668c960b78264db70c5f48c44d42b8fcb2fab93d23625532225efc`.
  Dùng làm reference; metrics từ pilot_summary là phép đo lịch sử, không phải
  đo mới trong Task 03A. Trước thí nghiệm mới cần tái đánh giá baseline cùng config.
- B: Student dùng **chỉ training labels đã duyệt**, checkpoint/run directory mới.
  So A0/B trên cùng val/test gốc, không dùng Teacher suggestions trên eval để
  chỉnh training labels/threshold. Tune chỉ trên val; test dùng một lần cuối sau khóa config.
- A0/B còn confound thêm training/data/budget, không kết luận nhân quả “Teacher
  giúp X%”. Muốn isolate hiệu quả: hai labelset cùng train image IDs, human-only
  và teacher-assisted, **cả hai đều được người duyệt**, annotator độc lập,
  cùng initialization/augment/epochs/input/NMS/seed/budget. Không dùng AI chưa duyệt
  làm control. Chưa thực hiện arm nào.
- Báo mAP50, mAP50-95, precision, recall theo class và source; số GT/pred/TP/FP/FN,
  size bins, negative FPR với denominator rõ, precision-recall curve và operating
  point cố định. Pin Ultralytics/version, dataset fingerprint, checkpoint hash,
  seed và eval parameters. Không so aggregate khác mixture như cùng benchmark.
- Gợi ý config cần khóa sau phê duyệt: imgsz=640, max_det=100, AP dùng confidence
  thấp cố định, P/R ở deployment threshold và/hoặc operating point đã chọn trên val.
  Đây là thiết kế, không khẳng định đã chạy lại hoặc đổi cấu hình model đang phục vụ.
- Bootstrap/CI nên theo scene/group, báo số group và giới hạn tương quan.
  Test hiện tại chỉ 15 TACO, không đại diện Đà Nẵng; 3 negative val không đủ đo FPR tin cậy.
- Phân tích hazard miss cần **nhãn hazard chuyên gia riêng**. Bộ 9 class hiện không
  có GT pin/y tế/phóng xạ nên không tính hazard recall từ nó. Phân tích sau theo
  visible/occluded/size/source và mức FN; RGB không phát hiện nhiễm bệnh/phóng xạ.

## Đề xuất taxonomy v2 — chưa áp dụng

Giữ object_group 9 lớp hiện tại; thiết kế schema/version và dataset riêng trước
khi thêm detector/head hay model mới. Các trục độc lập:

- Visual object type: pin nhìn thấy được, syringe/needle, thiết bị điện tử,
  khẩu trang/găng tay, bao bì khó. RecyBat hiện là classification ảnh một vật,
  không biến cả frame thành box ground truth khi chưa gán box.
- Material: unknown mặc định; chỉ xác nhận khi có căn cứ nhãn sản phẩm/nguồn tin
  đáng tin hoặc người có chuyên môn. Không ánh xạ bottle/cup/paper thành polymer,
  khả năng tái chế hay thùng rác một cách tự động.
- Risk/context tags: user_reported / expert_confirmed / unknown, giữ nguồn và
  mức chắc chắn. Khẩu trang/găng tay không tự thành rác lây nhiễm. Nghi nguy hại
  phải review riêng và double-review 100% mẫu nguy cơ cao.
- Có thể nhận dạng **biểu tượng cảnh báo** bức xạ sau gán nhãn; đó không phải
  phép đo chất phóng xạ và không được đặt class “ảnh an toàn”.

Chưa sửa mapping/checkpoint/backend/API production từ đề xuất này.

## Workspace schema 2 — taxonomy v2 (01/12/2026)

Schema 1 (Task 03A, 9 nhóm, chỉ ảnh train của `waste_multisource_v3`) giữ nguyên. Schema 2 phục vụ kế hoạch v2: nhận ảnh từ manifest bất kỳ (PlastOPol, Roboflow medical, TACO có license), 11 nhóm đọc từ `configs/taxonomy_v2.yaml` và được ghim bằng hash của **hợp đồng nhãn** (id, tên, nhãn tiếng Việt, vật liệu, luồng). Sửa ghi chú/số đếm trong file taxonomy không khóa workspace; đổi nhóm thì khóa.

- Mỗi box: `kind` (`object` / `ignore`), `class_id`, `material` (`plastic`, `paper`, `metal`, `glass`, `food`, `residual`, `unknown`), `food_residue` (`yes`/`no`/`unknown`, bắt buộc với `cup`, `paper`, `carton`, `bag_film`), `battery_visible`. Luật duyệt theo `docs/LABELING_GUIDE.md`; nháp được phép thiếu trường, duyệt thì không.
- `purpose` cố định theo workspace: `train` (export để train) hoặc `test` (export rồi khóa bằng `eval/run_eval.py lock`, `training_allowed=false`).
- Box có sẵn của nguồn (vd. box "litter" của PlastOPol) vào làm box gốc **chưa có nhóm**; người duyệt phải gán nhóm.
- Tọa độ theo pixel ảnh sau EXIF; export xoay sẵn ảnh có EXIF, ảnh thẳng thì copy nguyên byte.

```bash
T=experiments/teacher/.venv/bin/python          # venv Linux, khớp freeze Task 03C
$T -m scripts.teacher_student queue-pool --manifest <pool.json> --workspace data/teacher_student/<tên> --purpose train|test
$T -m scripts.teacher_student propose-local --workspace <ws> --artifact data/teacher_student/teacher_artifacts/grounding_dino_tiny \
    --output <ngoài-ws>.json --limit 200 --offset 0 --device cuda
$T -m scripts.teacher_student import-teacher --workspace <ws> --bundle <bundle>.json
$T -m scripts.teacher_student serve --workspace <ws> --port 8013
$T -m scripts.teacher_student export --workspace <ws> --output <thư-mục-mới>
```

Prompt Teacher v2 (`PHRASES_V2`): bottle, jar, can, cup, paper, cigarette, bottle cap, lid, plastic bag, plastic film, wrapper, face mask, glove, syringe, styrofoam, foam container, cardboard box, carton. Không có "medicine".

Workspace đã tạo: `data/teacher_student/medical_train_v1` (2.098 ảnh Roboflow v1 đã khử trùng lặp, mục đích train, chưa chạy Teacher).

Lưu ý: mã hậu xử lý Suggested và UI 4 lớp mô tả trong `docs/TASK03D_REPORT.md` không có trong repo hay bản sao nào trên máy; UI hiện tại là bản Task 03A cộng các trường schema 2.

## `postprocess.py` dựng lại (01/12/2026, `teacher-suggestions-v2`)

Mã Task 03D đã mất; module được viết lại từ quy tắc ghi trong `TASK03D_REPORT.md`, cho schema 1 và 2. Suggested là **view**: không ghi workspace, không sửa raw proposal/score/box; box ẩn luôn còn kèm lý do.

- Theo 03D: alias chỉ map cụm cùng một nhóm (`bottle jar` → bottle; `##per`, `cup bottle cap` giữ unknown); ẩn nghi trùng khi cùng lớp đã biết, IoU ≥ 0,85, tỉ lệ diện tích ≥ 0,8, lệch tâm ≤ 0,15 cạnh ngắn của box nhỏ, keeper theo score rồi proposal ID, không gộp dây chuyền/khác lớp/unknown; liệt kê mọi cặp IoU ≥ 0,8; tiny (cạnh < 3 px hoặc < 16 px²) chỉ gắn nhãn.
- Không có trong 03D, là **tùy chọn** (mặc định chỉ gắn nhãn): `min_score` theo nhóm, `hide_tiny`, `hide_oversized` (box ≥ 90% khung). Không có "ưu tiên nhãn": chồng lấn khác lớp chỉ gắn `cross_class_overlap`, box `medical` không bao giờ bị lớp khác ẩn.
- Schema 2: gợi ý mang sẵn `kind/material/food_residue/battery_visible` để đưa vào draft; vùng `ignore` của draft chỉ được đọc để gắn `inside_ignore_region`.

```bash
$T -m scripts.teacher_student suggest-compare --workspace <ws> --bundle <bundle>.json [--variants v.json]
```

Đợt thử 30 ảnh medical (`manifests/medical_train_sample300_seed42.json`, offset 0, 10/lớp, RTX 4050, 01/12): 13 giây cả nạp model, ~190 ms/ảnh, VRAM đỉnh 1,2 GB. Raw 189 box (6,3/ảnh) → Suggested 176 (13 nghi trùng); thêm `hide_oversized` → 141; không ảnh nào về 0 box. Ảnh có ≥ 1 box `medical`: găng tay 8/10, khẩu trang 4/10, bơm/kim tiêm 9/10; 133/176 box hiển thị mang nhãn không phải y tế trên ảnh chỉ có một vật y tế, tức lỗi chính là **sai lớp**, hậu xử lý không sửa được. Chưa chạy 300 ảnh, chờ duyệt ngưỡng.

### Đủ 300 ảnh medical (01/12/2026)

Thiết lập workspace `medical_train_s300_v1`: `{"hide_oversized": true}` (lệnh `set-postprocess`, lưu trong `workspace.json`, có kiểm tra khóa hợp lệ). Alias đơn từ `bag`/`foam`/`##m` không thêm (giữ unknown theo 03D). UI không đổi. Teacher ~200 ms/ảnh (p50 193 ms) trên RTX 4050; 300/300 ảnh đã import, 0 duyệt.

| Biến thể | Box | Box/ảnh | Ảnh 0 box | Ảnh tụt về 0 |
|---|---:|---:|---:|---:|
| Raw Teacher | 2.027 | 6,76 | 0 | — |
| Quy tắc 03D | 1.826 | 6,09 | 0 | 0 |
| 03D + `hide_oversized` (đang dùng) | 1.457 | 4,86 | 2 | 2 |

Ảnh có ≥ 1 box `medical` (sau thiết lập workspace): găng tay 68/100 (raw 69), khẩu trang 42/100, bơm/kim tiêm 94/100. `hide_oversized` ẩn **6/402 box y tế**; kiểm bằng mắt cả 6 đều là box đúng (vật chiếm 90–100% khung ảnh cận cảnh). 2 ảnh tụt về 0 box đều là ảnh găng tay mà box duy nhất (nhãn `plastic film`/`plastic bag`) bị ẩn vì quá to.

### Quy tắc bảo vệ `hide_oversized` (v2.1) và chia duyệt 3 người (02/12/2026)

- `postprocess.py` v2.1: `hide_oversized` **không bao giờ ẩn box `medical`** (ADR D7) và **không để ảnh về 0 box** (giữ box quá to có confidence cao nhất, gắn `kept_to_avoid_empty_image`). Trên `medical_train_s300_v1`: 0/402 box y tế bị ẩn, 0 ảnh tụt về 0 box (2 box được giữ), 1.465 box hiển thị (4,88/ảnh); ảnh có ≥ 1 box y tế: găng tay 69, khẩu trang 42, bơm/kim tiêm 94 /100.
- `experiments/teacher/split_workspace.py`: tách `medical_train_s300_v1` thành `medical_s300_p1..p3`, mỗi người 120 ảnh = 30 ảnh chung (10/lớp, seed 42) + 90 ảnh riêng (30/lớp, không trùng). Chép Teacher kèm bundle gốc, chép thiết lập hậu xử lý, **điền sẵn draft bằng box Suggested hiển thị** (người duyệt sửa lớp thay vì vẽ lại). Từ chối tách nếu workspace nguồn đã có review.
- `experiments/teacher/compute_kappa.py`: trên 30 ảnh chung đã duyệt, gom box 3 người (IoU ≥ 0,5; thiếu box = `absent`), in Fleiss' kappa và Cohen's kappa từng cặp cho nhóm và vật liệu, tỉ lệ đồng thuận, danh sách `image_id` bất đồng. κ < 0,6 → sửa guide rồi duyệt lại.
- `experiments/teacher/merge_workspaces.py`: gộp 30 ảnh Gold (`gold.json`: `{image_id: "medical_s300_p1"|...}`, bắt buộc cho ảnh bất đồng) + 270 ảnh riêng vào `medical_train_s300_approved`. Dừng ngay khi thiếu/thừa ảnh, trùng `image_id`, ảnh chưa duyệt, issue chưa giải quyết, dấu duyệt sai hoặc box thiếu trường schema 2; ký lại bằng khóa workspace gộp, giữ chữ ký gốc trong history.
- `serve --host 0.0.0.0` (LAN) bắt buộc **mã truy cập**: server in URL `http://<IP>:<cổng>/?access=<mã>` khi khởi động; thiếu mã trả 401. Chỉ gửi mã cho người duyệt.

### Tập test PlastOPol: Teacher và chia duyệt 3 người (02/12/2026)

- `plastopol_test_cross_v1` (purpose `test`, 200 ảnh, 477 box gốc `Trash` chưa có nhóm): Teacher chạy 1 phút 27 giây trên RTX 4050. Box Teacher trùng 321/477 box gốc (IoU ≥ 0,5; IoU trung vị 0,89). Bật `hide_oversized`: còn 1.080 box hiển thị (thay vì 1.321), số box gốc được khớp không đổi. **157 box "syringe" đều đáng ngờ**: xem tay 24 box thì cả 24 là ống hút, que, cành, đầu lọc thuốc lá. Người duyệt phải đổi lớp, coi gợi ý Teacher là chỗ để tìm vật, không phải đáp án.
- `split_workspace.py --common N`: tách không phân tầng (không cần `sample_class`). Lệnh `--common 30 --seed 42` cho `plastopol_test_p1..p3` = 30 ảnh chung + 57/57/56 ảnh riêng, không trùng nhau. Nháp **giữ nguyên box gốc của nguồn và để trống nhóm** (không chép lớp Teacher sang box người gắn, tránh lệch nhãn test); chỉ thêm box Teacher hiển thị nằm ngoài box gốc (IoU < 0,5) để bắt vật bị sót. Box gốc: p1 210, p2 223, p3 192; box Teacher thêm: 230 / 202 / 217.
- Gộp: `merge_workspaces.py --parent data/teacher_student/plastopol_test_cross_v1 --parts …plastopol_test_p1 …p2 …p3 --gold <gold.json> --out data/teacher_student/plastopol_test_cross_v1_approved`, sau đó `export` và `eval/run_eval.py lock` (không bao giờ train).
