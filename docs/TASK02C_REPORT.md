# Task 02C — Quét đa vật thể dùng YOLO

Ngày 10/11/2026. Nhánh `codex/yolo-teacher-student-pipeline`, HEAD giữ nguyên
`441551f`; không commit/push. Task 01/02A/02B không làm lại.

## Nguyên nhân và thay đổi

`App.jsx` chỉ chuyển tab `predict` sang YOLO ở Task 02B. Tab `detect` vẫn render
UI cũ, `handleDetect` gọi `/api/detect`, URL gọi `/api/detect/url`, nên ảnh hợp lệ
gặp 503 khi thiếu legacy weights. Listener Ctrl+V cũng còn ghi vào state cũ.

- Cả `predict` và `detect` render **một instance `YoloDetectionPanel`** ở cùng vị
  trí React, không key theo tab. Giữ ảnh, kết quả, lựa chọn card/box và khai báo khi
  chuyển qua lại hai tab. Đổi tiêu đề theo tab; giữ cả hai nút navigation.
- Tái sử dụng toàn bộ preview EXIF, SVG box, `WasteObjectCard`, validation và
  cancellation của Task 02B. Không viết detector/backend adapter mới.
- Dùng GET `/api/yolo/capabilities`, GET
  `/api/readiness?capability=yolo_detector`, POST `/api/yolo/detect` multipart.
  Readiness 503 hiển thị not-ready; artifact unavailable/invalid khóa phân tích.
  Artifact verified + transient error vẫn cho explicit retry và giữ cảnh báo 503.
  Capabilities/readiness mâu thuẫn hoặc lỗi transport bị chặn, có thông báo.
- Ctrl+V vào panel YOLO; listener App cũ chỉ còn áp dụng cho nhánh legacy.
  Kéo thả vào khung chọn ảnh dùng cùng handler; không tạo luồng inference riêng.
- Mọi object giữ số/màu/nhãn Việt/score/card và chọn hai chiều. Vật liệu mặc định
  **Chưa xác định**; chỉ lấy hướng dẫn theo khai báo qua `/api/safety/assess`.
  Pin chỉ mở luồng ảnh một vật sau lựa chọn; không tự scan pin trên ảnh nhiều vật.
  Không đổi mapping 9 nhóm, taxonomy 7, model weights hoặc backend contract.

## Các đường legacy còn trong source

| Luồng | API | Khả năng truy cập hiện tại |
|---|---|---|
| File đơn, URL, webcam, Grad-CAM | `/api/predict`, `/api/predict/url` | Code giữ ở `legacy_predict`; không có nút navigation công khai |
| Batch | `/api/predict/batch` | Cùng nhánh `legacy_predict`, chưa migrate |
| Multi-object cũ và URL | `/api/detect`, `/api/detect/url` | Code giữ ở `legacy_detect`; không có nút navigation công khai |
| Hiệu suất AI/XAI | `/api/model/metrics` | Tab còn hiển thị metadata/metrics legacy, chưa phải đánh giá YOLO mới |
| Lịch sử/analytics/feedback | API history/stats/feedback hiện có | Dữ liệu legacy; YOLO detect chưa ghi lịch sử/feedback |

Không có fallback legacy từ hai tab YOLO đang công khai. Không xóa code cũ hoặc
tự migrate URL/batch/webcam/history. Inventory: `logs/task02c/legacy_inventory.txt`.

## Kết quả kiểm thử thực tế

Tái sử dụng backend 8000 PID 18816 và Vite 5173 PID 9548; command/source đã kiểm.
Readiness YOLO HTTP 200, `experimental_loaded`, version
`yolo26n_multisource30_v1@dc8f481be166`, production-ready false.
Legacy readiness HTTP 503 là trạng thái đã biết, không cản YOLO.

| Ảnh có sẵn | Output quan sát ở browser 5173 |
|---|---|
| `val/warp_prepared_data_all_MGS-27-Oct_23-54-07.jpg` | 0 detection; có cảnh báo không kết luận an toàn |
| `val/hftaco_1312.jpg` | 1 detection |
| `val/hftaco_1365.jpg` | 2: bag_film_wrapper 30,3%; other_litter 29,2%; cả hai uncertain |
| `logs/task02b/real_photo_exif6.jpg` (ảnh thật dẫn xuất) | EXIF 6 chuẩn hóa 640×480; 2: cap_lid 31,9%, bag_film_wrapper 31,6% |

Đây là **số detection của model**, không phải nhãn đúng được người duyệt hoặc
phép đo accuracy. Ảnh 0 detection không được coi là ground-truth negative.

- Browser kiểm box → focus/highlight card và card → focus/highlight box; hai tab
  giữ kết quả/chọn vật thể, không hiển thị thông báo legacy trong luồng mới.
- Mobile viewport 390×844 (content width 375 do scrollbar): không tràn ngang;
  ảnh/SVG cùng kích thước. Sai số scale box so với `xyxy` <0,001 CSS px ở desktop
  và EXIF/mobile. Có screenshot và JSON geometry trong `logs/task02c/`.
- Upload/file chooser, preview, Ctrl+V thật đã chạy. Medical-sharp khai báo mở
  hướng dẫn có nguồn, ghi rõ thông tin do người dùng cung cấp. Lựa chọn pin mở
  SafetyPanel, không mang ảnh đống rác sang scan; nút scan khóa khi chưa chọn ảnh.
- Native fetch response trace từ browser ghi POST
  `http://127.0.0.1:5173/api/yolo/detect` HTTP 200 và hai GET YOLO/readiness.
  `network_main.json` là trace của shared fetch client, **không phải HAR toàn
  trình duyệt**. Kết hợp audit handler/navigation xác nhận luồng mới không gọi
  legacy. Tracing tạm đã gỡ; smoke source cuối vẫn có 2 detection.
- Backend thật: ảnh hỏng 400, file >10 MB 413, thiếu file 422; kết quả request lưu
  `backend_requests.json`. Browser cũng chặn ảnh hỏng/quá lớn trước upload.
- UI lỗi 400/413/422/500/503, unavailable, transient retry, timeout 30 s, hủy và
  đổi ảnh khi request đang chạy được kiểm bằng harness riêng 8012 + Vite 5174.
  Response lỗi trễ không ghi đè ảnh mới. Đây là fault injection, không phá model
  thật để gây 500/503. Evidence `browser_fault_http.json`, `browser_timeout.txt`,
  `browser_cancel_stale.txt`, `browser_readiness.txt`, `fault_requests.jsonl`.
- Console chính: **0 error / 0 warning** qua công cụ browser đã cung cấp.
  Không có DevTools Network/HAR API; không tuyên bố đã thu HAR toàn bộ traffic.

## Tests/build/lint

| Kiểm tra | PASS | FAIL | SKIP |
|---|---:|---:|---:|
| `npm.cmd --prefix frontend test` | 21 | 0 | 0 |
| `python -m pytest backend/tests tests --run-model-tests -q` (backend venv) | 217 + 4 subtests | 0 | 20 |
| Backend default không opt-in model (lần chạy trước) | 210 + 4 subtests | 0 | 27 |

20 skip opt-in do thiếu checkpoint legacy, không khôi phục theo chỉ đạo. Có 3
backend deprecation warnings cũ. Build PASS; lint exit 0 với **45 warnings cũ**,
không coi đây là lint sạch warning. Unit mới kiểm routing hai tab, capability
readiness, 503/transient/inconsistent states và giữ HTTP status/body khi lỗi.
Logs cuối: `frontend_tests_final.txt`, `backend_model_tests.txt`, `build_final.txt`,
`lint_final.txt`.

## Giới hạn và việc tiếp theo

- Lỗi legacy ở tab đa vật thể **đã sửa**, không tái hiện trong các ca đã chạy.
  Không phát hiện P0/P1 mới trong phạm vi smoke; không khẳng định model đủ tốt
  cho triển khai. Các ví dụ có score thấp và chưa có đánh giá độc lập Đà Nẵng.
- P2: Hai nút cùng chức năng còn gây hiểu nhầm. Đề xuất xin duyệt gộp thành một
  tab “Nhận diện rác” để giảm lựa chọn trùng và giữ một nơi hiển thị trạng thái.
  Task này giữ nguyên cả hai tab theo yêu cầu.
- P2: XAI/history/batch/webcam/URL legacy chưa chuyển YOLO; cần task riêng nếu
  muốn dùng. Không dùng metrics cũ để giới thiệu chất lượng model YOLO.
- P3: 45 lint warnings và 3 dependency deprecations cũ còn tồn tại.
- Chưa browser-test drag/drop native từ Explorer, tất cả EXIF orientations,
  Safari/Firefox/iOS, hoặc toàn bộ tabs ngoài luồng liên quan. Không claim đã test.

Harness 8012/5174 đã dừng; giữ 8000/5173 và review Teacher 8013 có từ trước.
Backend source + hai weights hash khớp baseline. DB metadata counts giữ
prediction_history=0/litter_reports=6; không gọi endpoint ghi/xóa dữ liệu người dùng.
Không train/download/restore/commit/push. Tiến trình: `logs/task02c/PROGRESS.md`.

File sửa: `frontend/src/App.jsx`, `frontend/src/components/YoloDetectionPanel.jsx`,
`frontend/src/utils/yoloView.mjs`, `frontend/tests/yoloView.test.mjs`,
`PROJECT_STATUS.md`, `CHATGPT_HANDOVER.md`, `docs/API_CONTRACT.md` và báo cáo này.
