# API contract — Task 01 + Task 02A + frontend Task 02B, ngày 10/11/2026

Contract trạng thái version **1.0**, bổ sung trên API 0.4.0. Không train, tải dữ
liệu, khôi phục MobileNet hoặc chuyển UI sang YOLO trong hai task này.
Task 02A bổ sung endpoint YOLO riêng và cập nhật readiness; không thay endpoint legacy.
Task 02B dùng contract này cho UI chính; không đổi API/schema backend.

## Health và readiness

`GET /api/health` trả **200** khi service trả lời được. Giữ các trường cũ:
`status`, `ai_model_loaded`, `checkpoint_loaded`, `model_architecture`,
`target_classes`, `uncertainty_threshold`, `error`.

**Các trường model cũ chỉ nói về legacy MobileNet**. `status=degraded` khi legacy
chưa sẵn sàng; đây không có nghĩa classifier pin cũng không sẵn sàng. Không đổi
thành `ok` giả để test pass. Trường mới:

- `contract_version="1.0"`, `service_alive=true`.
- `capabilities.legacy_classifier`: `legacy_unavailable` hoặc `legacy_loaded`;
  có code tích hợp legacy nhưng không có task khôi phục model này.
- `capabilities.yolo_detector`: từ Task 02A đã tích hợp endpoint thử nghiệm;
  `experimental_not_loaded`/`experimental_loaded` khi artifact hợp lệ, các trạng
  thái unavailable/invalid/load/inference error khi không sẵn sàng. Không coi
  artifact tồn tại là model đã nạp hoặc đủ chất lượng triển khai.
- `capabilities.battery_classifier`: trạng thái classifier pin đang cấu hình.
- Mỗi capability có `model_loaded`, `runtime_ready`, `production_ready`,
  `experimental`, `integrated`, `artifact_files_present`, `artifact_verified`, `reason`.

`GET /api/readiness?capability=...` yêu cầu chọn đúng một trong ba capability
trên. Trả **200** nếu `runtime_ready=true`, **503** nếu chưa sẵn sàng; payload:

```json
{
  "contract_version": "1.0",
  "capability": "yolo_detector",
  "ready": true,
  "model": {
    "status": "experimental_not_loaded",
    "model_loaded": false,
    "runtime_ready": true,
    "production_ready": false,
    "experimental": true,
    "integrated": true,
    "artifact_files_present": true,
    "artifact_verified": true,
    "reason": "YOLO nhóm vật thể đã tích hợp để thử nghiệm; chưa đủ điều kiện triển khai không giám sát."
  }
}
```

`artifact_files_present` tùy máy; ví dụ có file không chứng minh model đã nạp.
Thiếu/sai tên capability trả **422**, không tự chọn một model để báo ready.
Readiness ở đây có phạm vi **suy luận của từng capability**, không phải kiểm định
chất lượng model, tính sẵn sàng toàn bộ database hay chứng nhận triển khai.
`production_ready=false` cho các model hiện tại.

Ví dụ trên ứng với artifact YOLO đã được xác minh ở máy hiện tại, trả HTTP 200
cho thử inference. Máy thiếu artifact sẽ trả 503, không tự tải model.

## YOLO detector — mới ở Task 02A

`POST /api/yolo/detect`, multipart field **file**, endpoint riêng; không đổi
`/api/predict`, `/api/detect` hoặc `/api/safety/scan`. `GET /api/yolo/capabilities`
trả capability chi tiết, model identity/mapping và ngưỡng hiện tại.

Artifact mặc định (từ 16/12/2026, ADR D16): `runs/waste_pilot/yolo26n_v4_960/weights/best.pt`
(bản lưu: `models/registry/detector/v2.0`; model cũ v1.0 `yolo26n_multisource30_v1` ở `models/registry/detector/v1.0`)
và `pilot_summary.json`; manifest đi kèm code:
`backend/app/yolo_detector_manifest.json`. Không cần dataset để phục vụ inference.
`YOLO_DETECTOR_RUN` cho phép đổi thư mục chứa **bản sao cùng artifact đã xác minh**;
weights hoặc metadata khác hash sẽ bị từ chối. Không tự chọn checkpoint khác.

Mapping đã đối chiếu checkpoint names/head nc=9, per_class metadata, dataset YAML
khớp hash training và taxonomy script. Không suy ra từ bảy nhãn vật liệu cũ:

| class_id | class_name |
|---:|---|
| 0 | bottle_jar |
| 1 | can |
| 2 | cup |
| 3 | carton |
| 4 | cap_lid |
| 5 | bag_film_wrapper |
| 6 | paper |
| 7 | cigarette |
| 8 | other_litter |

Model: YOLO26n, task detect, run version `yolo26n_v4_960`, weights SHA-256
`5f2065287cd06e001fd00a52e7fee0b5642aace839a06eeb60ffc69bad3852af`.
Checkpoint và runtime Ultralytics đã xác minh là **8.4.208**; khác phiên bản runtime
thì báo unavailable, không tự cài lại. Run metadata cũng được pin hash trong manifest.
Khi nạp thật còn kiểm task/names/head/version; không chỉ dựa vào report JSON.

Response 200 được định nghĩa bởi `DetectionResponse` trong OpenAPI:

| Trường | Ý nghĩa |
|---|---|
| `success`, `inference_status` | true, completed — forward pass hoàn tất |
| `detection_status` | detections_found hoặc no_detections_above_threshold |
| `detections[]` | class_id, class_name, label_vi, confidence, bounding_box, is_uncertain, uncertainty_note |
| `bounding_box_format` | xyxy_pixels: [x1,y1,x2,y2], clip trong kích thước ảnh, không box suy đoán |
| `coordinate_space`, `image_width`, `image_height` | tọa độ pixel trên ảnh **sau EXIF transpose**, dùng kích thước này khi vẽ UI |
| `model` | model_id, architecture, model_version dạng run@hash, task, taxonomy, checksum, versions, input_size, class_mapping 9 nhãn |
| `quality_assessment` | kết quả validator model-independent của Task 01 |
| `confidence_threshold`, `uncertainty_threshold` | ngưỡng đã dùng cho request |
| `device`, `processing_time_ms` | CPU; thời gian adapter gồm kiểm artifact/chờ lock/nạp/inference, không gồm upload/decoder |
| `experimental`, `production_ready` | true / false |
| `is_uncertain`, `uncertainty_note` | toàn response luôn bất định do model còn thử nghiệm; detection riêng dưới ngưỡng review có cờ/note riêng |
| `hazard_assessment`, `confirmed_safe` | not_assessed / false; không xác định pin, medical hay phóng xạ |
| `label_vi`, `guidance`, `tips` | giải thích tiếng Việt; không tạo hướng dẫn bỏ thùng theo nhóm vật thể |

`confidence` là score model, `confidence_is_calibrated_probability=false`.
Không dùng score để tuyên bố accuracy hoặc ngưỡng an toàn. Không có detection
vẫn là inference completed nhưng không khẳng định không có rác hoặc vật nguy hại.
Không ghi ảnh/prediction vào DB/history, không xuất annotated image/base64 trong
endpoint này. Task 02B đã render box phía client, không tự ghép taxonomy cũ.

Cấu hình môi trường (không override bằng input của người upload):

- `YOLO_CONFIDENCE_THRESHOLD`: mặc định **0.25**, lọc detection.
- `YOLO_UNCERTAINTY_THRESHOLD`: mặc định **0.50**, đánh dấu score cần review.
- Phải hữu hạn và `0 < confidence <= uncertainty <= 1`. Cấu hình sai báo 503
  `invalid_configuration`, không âm thầm dùng lại default. Các ngưỡng là lựa chọn
  kỹ thuật thử nghiệm, chưa hiệu chỉnh/xác nhận trên dữ liệu Đà Nẵng.
- Input size 960 theo run (manifest `imgsz`); CPU, max_det=100; không train/download khi inference.

Trạng thái YOLO: unavailable, invalid_artifact, invalid_configuration,
experimental_not_loaded, experimental_loaded, load_failed, inference_error.
`runtime_ready` true chỉ ở hai trạng thái experimental; `model_loaded` gắn với
artifact đang cấu hình. GET chỉ kiểm artifact/config/dependency, không nạp model.
Lỗi runtime có thể retry bằng request mới; GET phản ánh lỗi đến khi retry thành
công hoặc artifact đổi. Mapping/weights/config sai phải được sửa đúng trước.

HTTP 400/413/422 theo Task 01 được kiểm **trước** model readiness. HTTP 503 cho
model/artifact/config/load unavailable; HTTP 500 cho forward pass/output lỗi,
không có detection giả. Hai lỗi 5xx có schema `YoloErrorResponse`:

```text
detail: {
  code: yolo_model_unavailable | yolo_invalid_artifact | yolo_invalid_configuration |
        yolo_dependency_unavailable | yolo_load_failed | yolo_inference_error,
  status: trạng thái tương ứng,
  capability: yolo_detector,
  inference_status: not_started | failed,
  message: giải thích tiếng Việt
}
```

Chưa thêm URL/batch/ghi history/feedback cho YOLO; không dùng endpoint legacy để
ngầm chuyển sang taxonomy chín nhóm. Chất lượng detector còn thấp và test pass
chỉ chứng minh hành vi phần mềm/contract, không chứng nhận triển khai model.

## Battery capabilities

`GET /api/safety/capabilities` giữ các trường trước đây, thêm
`artifact_verified`, `runtime_ready`, `production_ready`, `experimental`,
`readiness_status`, `readiness_reason`.

| Trạng thái | Ý nghĩa | Runtime ready |
|---|---|---|
| `unavailable` | Thiếu weights/report hoặc thư viện suy luận | false |
| `invalid_artifact` | JSON/threshold/nhãn/hash không hợp lệ | false |
| `blocked` | Report chưa cho phép `runtime_enabled=true` | false |
| `experimental_not_loaded` | Xác minh file/report/nhãn/hash/dependency, nạp lười khi scan | true |
| `experimental_loaded` | Đã nạp và suy luận thành công với đúng artifact đang cấu hình | true |
| `load_failed` | Lần nạp/suy luận hiện tại thất bại | false |

`runtime_ready=true` cho pin nghĩa là đủ điều kiện thử suy luận, không phải probe
inference/accuracy khi gọi GET. Lần scan thật vẫn có thể trả 503; sau lỗi đó
readiness phản ánh `load_failed`. GET không import/nạp model hay tải weights.
Scan kế tiếp có thể thử lại; đổi artifact/report sẽ tạo danh tính cache mới.

`ai_model_loaded` gắn với **đường dẫn + mtime weights/report hiện tại**, không dựa
vào việc cache từng chứa một model khác. Hash weights phải khớp report, nhãn đúng
`battery`, `not_battery`. Không suy ra an toàn từ một kết quả âm tính.

## Thứ tự validation và HTTP status

File được đọc tối đa 10 MB + 1 byte để phát hiện quá giới hạn; đóng UploadFile
sau khi đọc. Kiểm bytes → định dạng/nội dung ảnh → giới hạn điểm ảnh/chất lượng
→ readiness model → inference. MIME/đuôi tên tệp không thay thế kiểm nội dung.

| Trường hợp | HTTP |
|---|---|
| Thiếu field bắt buộc, schema không hợp lệ | 422 |
| File rỗng/hỏng, định dạng không hỗ trợ, kích thước nhỏ/ánh sáng bị từ chối | 400 |
| Vượt 10 MB hoặc vượt 20 megapixel | 413 |
| Ảnh hợp lệ nhưng legacy/model pin chưa sẵn sàng | 503 |
| Ảnh hợp lệ, inference thành công | 200 |

Áp dụng cùng decoder cho `/api/predict`, `/api/detect`, `/api/safety/scan`.
Các URL routes kiểm URL, giới hạn tải và ảnh trước readiness; giữ nguyên 413 thay
vì bắt `HTTPException` rồi đổi thành 400. Lỗi tải URL trả 400 như trước.
SSRF/private IP/redirect hardening vẫn là việc chưa làm, không được coi task này
đã giải quyết bảo mật URL.

Batch giữ envelope **200** và `successful/failed/items` như trước, thêm
`items[].status_code` (200/400/413/503/500) để không che lỗi từng ảnh. Không đổi
toàn bộ batch thành 503 nếu có một item thiếu model.

Thay đổi status có chủ đích: safety scan trước trả 422 cho file/chất lượng sai,
nay trả **400** thống nhất với upload khác; 422 dành cho schema. Frontend hiện
đọc lỗi mọi HTTP non-2xx nên không cần migration UI. Legacy payload thành công
và các trường uncertainty/quality/hướng dẫn được giữ.

## Test và phạm vi được xác minh

Chạy từ root bằng backend venv; không cần API cổng 8000 hay GPU cho nhóm offline:

```powershell
backend\.venv\Scripts\python.exe -m pytest backend/tests tests -m "not integration and not model" -q
backend\.venv\Scripts\python.exe -m pytest backend/tests -v
backend\.venv\Scripts\python.exe -m pytest backend/tests tests --run-model-tests -v
```

- `integration`: tự khởi động API localhost cổng tạm, database tạm; không chạm
  history/service đang chạy của người dùng. Dọn subprocess sau suite.
- `model`: opt-in `--run-model-tests`, chỉ dùng artifact/ảnh có sẵn. Thiếu legacy
  checkpoint thì skip có lý do, không tạo weights thay thế hoặc khôi phục model.
- Unit/real-model tests chặn tải qua urllib/Torch hub. News unit kiểm logic bằng
  fallback offline, không xác minh tin tức ngoài Internet.
- Hai file `test_gatekeeper_benchmark.py`, `test_ood_evaluation.py` là script
  đánh giá độc lập, không có test function pytest; loại khỏi discovery để tránh
  model/network side effects khi import. Không xóa nội dung và không tính là pass.
- Regression bắt buộc không cần weights: health degraded, readiness từng model,
  malformed/oversized/quality/URL/batch và cache model khác đường dẫn.
- Test opt-in dùng weights pin thật: inference, đổi đường dẫn cache, hash report
  sai, report bị chặn/hỏng, fault injection lỗi loader. Không tạo score giả.

Ba lỗi trước đã xử lý theo contract: health assertion dựa trạng thái legacy thật;
ảnh hỏng trả 400 trước readiness; disclaimer kiểm ý nghĩa hạn chế thay chữ hoa.
Không thay đổi disclaimer sản phẩm để phục vụ một assertion nguyên văn.

## Frontend consumer — Task 02B + 02C

- Tab Phân Loại Rác và Quét đa vật thể dùng chung một `YoloDetectionPanel`;
  chuyển qua lại giữ ảnh/kết quả/lựa chọn và khai báo, không tạo bản kết quả riêng.
  Gọi GET `/api/yolo/capabilities`, GET `/api/readiness?capability=yolo_detector`,
  POST `/api/yolo/detect` (multipart file).
  Không fallback sang `/api/predict` hoặc `/api/detect` khi lỗi YOLO.
- Readiness503 được đọc như trạng thái model not-ready, không che bằng lỗi GET
  chung. Capabilities/readiness mâu thuẫn hoặc transport error khóa phân tích;
  explicit transient retry vẫn giữ cảnh báo not-ready như quy tắc bên dưới.
  Đây là thay đổi consumer, không thay response/schema/status backend.
- Client kiểm MIME/10 MB/64 px/20 MP, chuẩn hóa EXIF thành JPEG, preview và upload
  cùng bytes. Backend tiếp tục dùng validator chung; client không thay validation server.
- Chỉ vẽ response inference completed, task detect/taxonomy object_groups, mapping
  9 nhóm và dimensions/xyxy/coordinate_space khớp ảnh; phản hồi sai bị từ chối.
- SVG scale theo ảnh; box/card dùng cùng index và class mapping từ response.
  Không tạo phân loại vật liệu hoặc hướng dẫn theo class YOLO.
- User report riêng gửi JSON `/api/safety/assess`; label vật liệu có ghi nguồn
  người dùng/chưa xác minh. Không tự chạy `/api/safety/scan` trên ảnh detector.
- Abort + sequence guard bỏ request cũ khi đổi/xóa ảnh/hủy/unmount; timeout 30 s.
  500/503 hiển thị message lỗi. Missing/invalid artifact khóa phân tích; khi
  `artifact_verified=true` và status `load_failed`/`inference_error`, cho phép
  POST retry với cảnh báo not-ready vì GET refresh không tự xóa lỗi runtime.
- Chưa thêm history/URL/batch/webcam/feedback YOLO; giữ contract/backend legacy.
  UI `legacy_predict`/`legacy_detect` giữ trong source nhưng không có navigation
  từ hai tab nhận diện. Metrics/XAI legacy chưa đại diện model YOLO.

## Decision Engine v1 — `/api/decision/*` (05/12/2026)

Kế hoạch v2 mục 3: nhóm vật thể → vật liệu (bảng ánh xạ) → thùng, kết thúc ở 1 trong 4 trạng thái.
Luật và ngưỡng: `configs/decision_engine_v1.yaml` (nhóm/vật liệu đọc từ `configs/taxonomy_v2.yaml`).
**Ngưỡng là tạm thời** (`thresholds.status = provisional_not_tuned_on_val_dev`): phải chọn lại trên `val_dev`, không chọn trên test.

- `GET /api/decision/info`: phiên bản engine, `config_sha256`, ngưỡng, nhóm, vật liệu, nhóm detector hiện tại còn thiếu.
- `POST /api/decision/analyze` (multipart `file`): chạy detector YOLO (taxonomy v1, chuẩn hóa sang nhóm v2 bằng
  `detector_adapters.object_groups_v1`) + nhánh pin (cả ảnh và crop từng vật, tối đa 20 crop) + luật quyết định.
  Trả `objects[]` (`detection`, `decision`, `knowledge_base`, `battery`), `state_counts`, `image_hazard`,
  `battery_branch` (`completed` / `unavailable` / `failed`; không chạy được thì không kết luận "không có pin"), `limitations`.
- `POST /api/decision/resolve` (JSON `{group, material?, food_residue?}`): áp câu trả lời cho vật `CONFIRM`, trả `ACCEPT` kèm thùng.
  `food_residue` = `yes` hoặc `unknown` với giấy/nhựa → `residual` (Còn lại). Nhóm `medical`/`other_litter` bị từ chối (400).

Thứ tự luật cho mỗi vật: crop pin dương tính → `HAZARD`; `medical` ≥ ngưỡng → `HAZARD`, dưới ngưỡng → `REVIEW` (dặn không chạm tay);
`other_litter`, confidence < 0,5, cạnh box < 32 px hoặc ảnh có cảnh báo chất lượng → `REVIEW` (không có thùng);
`cup` → `CONFIRM` (vật liệu + dính thức ăn); `paper`, `carton`, `bag_film` → `CONFIRM` (dính thức ăn); còn lại → `ACCEPT`.
**Ghi đè pin cả ảnh:** khi nhánh pin báo dương tính trên cả ảnh, không vật nào được nhận thùng thường (mọi `ACCEPT`/`CONFIRM` → `REVIEW`).

Thùng theo Khoản 1 Điều 75 Luật BVMT 2020 (nhóm 1 tái chế / 2 thực phẩm / 3 khác; nguy hại 3.1). **Không trả màu thùng**:
chưa tìm thấy quy định màu thùng của Đà Nẵng. Detector hiện tại chưa có nhóm `medical`, `styrofoam`.

Đo nhanh trên dữ liệu phát triển (split test của `battery_multisource_v2`, đã dùng khi làm classifier pin, **không phải `test_hazard_v1`**,
không dùng cho G2): ảnh pin 579/589 được gắn cờ nguy hại, 0/589 ảnh còn được gợi ý thùng thường; ảnh không pin 5/171 bị báo nhầm pin.
Latency `/analyze` trên CPU 0,16–0,43 s/ảnh với 1–4 vật (lần đầu ~1,6 s do nạp model). Test: `backend/tests/test_decision_engine.py`.

## Ghép đôi điện thoại ↔ màn hình lớn — `/api/pair/*` (05/12/2026)

- `POST /api/pair/sessions` → `{session_id, expires_in_s, access_code, lan_addresses}` (mã chỉ trả cho client đã qua kiểm tra truy cập).
- `POST /api/pair/sessions/{id}/analyze?source=phone|display` (multipart `file`) → `{seq, version, result, image_url, …}`; `result` giống `/api/decision/analyze`.
- `GET /api/pair/sessions/{id}` → `{seq, latest}` — màn hình lớn hỏi mỗi 1,2 s. `GET …/results/{seq}/image.jpg` (ảnh đã thu nhỏ ≤ 1280 px).
- `POST …/results/{seq}/objects/{index}/resolve` (JSON như `/api/decision/resolve`) → chỉ nhận khi vật đang `CONFIRM` và đúng nhóm (409/400 nếu không); tăng `version`.
- `GET /api/pair/qr.svg?data=<url http(s)>`, `GET /api/pair/lan`.
- Bộ nhớ: tối đa 50 phiên, 5 kết quả/phiên, hết hạn 3 giờ, **không ghi đĩa**.

`POST /api/decision/contribute` (multipart `file`, `consent=true`, `meta` JSON object) → lưu ảnh + JSON vào `data/contributions/`, `never_test: true`. Ảnh được xoay theo EXIF rồi mã hóa lại, **không giữ EXIF, GPS hay metadata nào** (`metadata_removed: true`). Khóa giống tọa độ trong `meta` (`lat`, `lon`, `gps`, `location`…) bị bỏ ở mọi cấp; chỉ giữ `city`.
`GET /api/demo/scorecards`: tóm tắt `eval/scorecards/*.json`; tập tên `smoke*` được đánh dấu không chính thức.
Giao diện lấy tên các nhãn góp ý từ `GET /api/decision/info` (`feedback_labels`).
Khi gửi góp ý, `meta.feedback` chứa `comment` (tối đa 1000 ký tự), `annotations` (tối đa 50) và `demo_id` nếu dùng ảnh mẫu.
Mỗi nhãn có `kind` (`correction`, `missed`, `not_waste`), `box` theo `[x1, y1, x2, y2]` chuẩn hóa [0, 1] trên ảnh đã xoay đúng chiều, và `object_index` (từ 0) cho khung của model.
Nhãn vật dùng tên nhóm taxonomy v2, `battery` hoặc `custom` kèm `custom_label`. Mỗi lần gửi có mã riêng để giữ các góp ý trên cùng một ảnh. Góp ý cho ảnh mẫu có thêm `never_train: true`.

Mã truy cập LAN: `WASTE_ACCESS_CODE` (≥ 12 ký tự) bật middleware `lan_access.py`; client loopback được miễn.

## Luật theo thành phố (05/12/2026, ADR D8)

- `GET /api/decision/cities` → `{default: "danang", cities: [{id, name_vi, name_local, country, city_name_status, source, bins}]}`.
- `POST /api/decision/analyze?city=<id>` (mặc định `danang`); kết quả có `city`. Với thành phố Nhật: mỗi quyết định có `city`, `item` (`id`, `name_vi`, `note`, `detail_unverified`), `bin` (`id`, `name_vi`, `name_local`, `kind`, `howto`) hoặc `parts` (vật nhiều phần); câu hỏi có `id: "kind"`, lựa chọn là mã vật.
- `POST /api/decision/resolve` với `{group, city, answer}` cho thành phố Nhật; pin dùng `group: "battery"`.
- `GET /api/decision/lookup?city=&q=` → tra danh mục vật của thành phố theo tên Việt, bí danh hoặc tên Nhật (không phân biệt dấu).
- Phiên ghép đôi nhớ thành phố: `POST /api/pair/sessions?city=`; ảnh mẫu: `POST /api/demo/set/{id}/analyze?city=` (replay ánh xạ lại từ quyết định đã lưu).
- Kết quả của `/api/decision/analyze` và `/api/demo/set/{id}/analyze` có thêm `analysis_id`.
  - `POST /api/decision/analyses/{analysis_id}/city?city=<id>` trả lại cùng ảnh đó theo luật của thành phố khác. Lời gọi này **chỉ chạy lại tầng luật**, không gọi YOLO, Grounding DINO hay nhánh pin.
  - Phân tích được giữ trong RAM tối đa 3 giờ (tối đa 200 ảnh), không ghi đĩa; `analysis_id` là token ngẫu nhiên.
  - Hết hạn hoặc không có thì trả `410`, và client yêu cầu người dùng chọn lại ảnh. Model không bao giờ tự chạy lại.
  - Câu trả lời người dùng đã chọn cho các vật bị đặt lại, vì câu hỏi khác nhau theo thành phố.
- `GET /api/decision/regions` (ADR D11) → `{version, source, license, coordinates, cities: {<id>: {osm_relation, bbox: [minLon, minLat, maxLon, maxLat], polygons: [[outer, holes...]], areas: {<area>: {osm_relation, bbox, polygons, note_vi}}}}}`. `areas.former_quang_nam` (trong `danang`) mang ghi chú chuyển tiếp.
  - Đây là ranh giới rút gọn của từng thành phố, lấy từ OpenStreetMap (ODbL).
  - Trình duyệt tự đổi tọa độ ra thành phố trên máy, không gọi dịch vụ ngoài. Server **không bao giờ nhận tọa độ**: client chỉ gửi `?city=<id>`.

## Nhánh mở rộng (05/12/2026, ADR D9)

`/api/decision/analyze` thêm vật do Grounding DINO gợi ý: `detection.source = "open_vocab"`, `detection.class_name = "open:<khái niệm>"`, `class_id = -1`;
quyết định luôn `CONFIRM` với câu hỏi `kind` (`yes` / `no`). Trả lời bằng `POST /api/decision/resolve {group: "open:<khái niệm>", answer, city}`.
Kết quả có `open_vocab: {status, device, ms, objects}`; `GET /api/decision/info` có `open_vocab` (trạng thái nạp). `status = failed/disabled` thì không có vật mở rộng nào.
