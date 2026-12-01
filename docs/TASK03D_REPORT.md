# Task 03D — Suggested labels và quy trình review

Cập nhật 11/11/2026, tiếp nối kết quả Teacher ngày10/11. Không chạy lại Teacher,
không train/download/commit/push. Phân tích đúng99 proposal đã lưu của10 ảnh03C.

## Kết quả hậu xử lý, chưa phải cải thiện accuracy

| Chỉ số | Raw Teacher | Suggested |
|---|---:|---:|
| Proposal được giữ trong provenance | 99 | 99 |
| Box hiển thị mặc định | 99 | 89 |
| Unknown | 21 | 9 |
| Cặp hình học IoU≥0,8, mọi class | 31 | 17 trong89 box đang hiện |
| Nhóm nghi trùng class-aware | — | 9 nhóm,10 box tạm ẩn |
| Reference được người duyệt xác nhận | 0 | 0 |

Không gọi các thay đổi này là accuracy/precision/recall tăng. Không tạo nhãn
ground truth hoặc sửa99 raw proposal; Suggested là view có thể khôi phục.
Evidence `logs/task03d/postprocess_report.json`, `raw_vs_suggested.json`.
Hàng review người thật: `human_review_queue.csv` (99 proposal) và
`image_review_queue.csv` (10 ảnh), đều pending/chưa có reviewer; không phải nhãn duyệt.

## 1. Unknown labels

Đã giải quyết **12/21** bằng bảng alias đầy đủ, version `teacher-suggestions-v1`:

| Raw phrase | Số proposal | Mapping có căn cứ |
|---|---:|---|
| bottle jar | 11 | bottle và jar cùng thuộc object group0 `bottle_jar` |
| bag wrapper | 1 | bag và wrapper cùng thuộc group5 `bag_film_wrapper` |

Giữ9 unknown:wrap2, carton wrapper1, bottle wrapper1, bottleper1, ##per1,
##on1, cup bottle cap2. Không đoán fragment hoặc ép phrase trộn class vềother_litter.
Tách WordPiece theo từ điển tokenizer local xác nhận wrapper→wrap+##per,
carton→cart+##on; **không có token activation/mask gốc để phục hồi ngữ nghĩa**.
Không chạy neural inference để kiểm token. Score/raw_label/raw_class/box và
Teacher bundle hash giữ nguyên; Suggested lưu mapping rule/lý do/hash/version riêng.
Chưa ánh xạ thành vật liệu, pin hoặc nhãn nguy hại ngoài9 nhóm.

## 2. Grouping/NMS có thể khôi phục

- Giữ danh sách31 cặp IoU≥0,8 để người kiểm, kể cả khác class/unknown.
- Chỉ tạm ẩn khi **cùng class đã biết**, IoU≥0,85, area ratio≥0,8 và offset tâm
  ≤0,15 kích thước cạnh nhỏ hơn. Chọn keeper theo score, tie-break proposal ID.
- Mỗi candidate phải khớp trực tiếp keeper; không gộp theo chuỗi A–B–C nếu A–C
  không đạt. Không gộp cross-class hoặc unknown, không fusion tọa độ, không đổi score.
- Đây chỉ là **nghi trùng**, không chứng minh một vật hay hai vật chồng nhau.
  Có raw layer, nút khôi phục từng box và toggle toàn bộ box đang ẩn.
  Khôi phục hiển thị là view tạm; Accept/Edit ghi vào draft khi người bấm lưu.
  Mọi candidate đang ẩn vẫn cần Accept/Edit/Reject trước approve.
- Không xóa annotation gốc hoặc raw output. Nhóm có ID gắn image hash và members;
  bộ Suggested có raw bundle/proposal hash, settings và hash kết quả để chống save stale.

## 3. Phân tích11 tiny box

Cả11 ở hai ảnh:10 trong`hftaco_1107.jpg`,1 trong`hftaco_136.jpg`.
Theo class: **6 cap_lid +1 cigarette trong prompt;4 other_litter ngoài prompt**.
Cạnh nhỏ nhất khoảng1,92px, các cạnh khoảng1,92–15,49px. Tiêu chí tiny: cạnh<3px
hoặc area<16px². Best-IoU raw/Suggested tới11 box đều dưới0,5; không gọi đây là
11 FN đã xác nhận. Nhãn source cũng cần kiểm lại hình học/class/ngữ nghĩa.
Chi tiết từng kích thước, class, prompt coverage và box nằm trong report JSON.

**Kế hoạch thử sau phê duyệt mới, chưa thực hiện:** tile128/256px với overlap25%,
resize tile tới640; so với full frame640 và một mức960/1280 nếu được duyệt VRAM.
Ưu tiên raw ảnh độ phân giải cao **đã xác minh hash/geometry** nếu còn giữ; phóng
ảnh processed640 không phục hồi chi tiết đã mất. Lưu crop offset/scale/hash và
chiếu box về tọa độ ảnh gốc trước QA/dedup; kiểm vật qua biên tile và giữ raw
tile proposals. Đo VRAM/latency/annotation QA, không cam kết gain hoặc đủ bộ nhớ.
Tiling không tự giải quyết4 other_litter ngoài phạm vi prompt. Không chạy tile,
multi-scale, tải ảnh hay model mới trong03D; không dùng val/test để sửa train.

## 4. Review UI và lưu vết

- Bốn lớp riêng: Original, Teacher thô, Suggested, bản nháp. Nhãn màu unknown,
  duplicate, disagreement, tiny; bảng tiny source riêng để không lẫn tiny proposal.
- Bộ lọc ảnh có Teacher/chưa duyệt/đã duyệt và vấn đề; bộ lọc proposal theo trạng
  thái/tags. Dirty guard giữ thay đổi chưa lưu khi chuyển ảnh hoặc bộ lọc.
- Từng proposal có Accept/Edit/Reject, ghi chú; unknown không được Accept trực
  tiếp. Reject cần lý do; Edit trước approve phải sửa thật và có lý do.
  Không thêm cùng một proposal hai lần, không xóa source khi Reject.
- Net box delta thêm/sửa/xóa so với original và số quyết định từng loại lưu
  trong `quality_review`/history; thời gian hoạt động do client báo, dừng khi ẩn
  tab/idle60s. Có CAS revision tránh double-count khi replay save.
  **Không dùng thời gian automation làm số đo công review của người**.
- Approve vẫn cần reviewer, rights,4 checklist và giải quyết issues; bổ sung
  xác nhận trực tiếp của người, hash Suggested đúng và quyết định tất cả proposal,
  kể cả candidate đang ẩn. Không có auto-approve; test_only chặn approve/export.
- MAC approval bao phủ quality metadata. Export tương lai giữ quality_review
  trong manifest; **không export training data thật trong task này**.

GET item/queue chỉ tính view, không ghi workspace. POST review giữ tương thích
draft/hold cũ khi không có quality payload; **approve contract đổi có chủ đích**,
client cũ phải tải UI mới và xác nhận đầy đủ. Tham khảo protocol đã cập nhật.

## 5. Matching1–1 và giới hạn reference

`class_aware_matches` là maximum-cardinality bipartite matching tại IoU0,5,
ưu tiên cạnh IoU cao theo thứ tự xác định; không để nhiều prediction match một
reference. Không phải AP hoặc accuracy. Evaluation qua `evaluate_reviewed` và
GET `/api/items/{id}/evaluation?variant=raw|suggested` chỉ được chạy khi có output
Teacher, reference approved, human confirmation và MAC hợp lệ.
Reference Teacher-assisted có nguy cơ bias, không phải test độc lập.

Hiện0 approved nên **không có FP/FN/P/R mới**; các trường metrics vẫn null.
Agreement/disagreement với nhãn gốc chỉ là dấu hiệu QA. Tiny/unknown/duplicate/
coverage được báo riêng, không gộp thành một điểm chất lượng.

## 6. Kiểm thử và bảo toàn

- Full regression: **262 PASS /0 FAIL /27 SKIP +4 subtests PASS**,3 warnings cũ.
  Trong đó97 pipeline tests (35 mới cho mapping/grouping/raw preservation/
  matching/review gates/time/provenance).27 skip là model opt-in/legacy, không
  phải Teacher inference mới. Logs `full_tests.txt`.
- Sau bổ sung quality metadata cho export: **7 export regression PASS**,
  55 deselected; chỉ fixture synthetic trong thư mục tạm, không nhãn thật.
- JS geometry **2 PASS**, static JS parse PASS, React build PASS; lint exit0 còn
  **45 warnings cũ**. Không thay React app hoặc backend sản phẩm trong03D.
- Browser trên workspace clone **test_only** riêng8014: Original20/Raw15/
  Suggested10 ở ảnh đầu; restore→11; unknown Accept bị chặn; Accept/Edit/Reject,
  thêm/sửa/xóa net1/1/1, lưu/reload, filters, matching gate và approval gate PASS.
  Thời gian clone lưu76.617ms là automation/client report, không human benchmark.
- Browser trên workspace thật8013 chỉ đọc: Suggested đúng,150 pending/0 approved,
  human checkbox bỏ trống; không bấm Save/Accept/Edit/Reject/Approve trên dữ liệu
  thật. Console test/real0 error/warning. Screenshot/DOM trong `logs/task03d/`.
- Toàn bộ workspace150, raw bundle/logs03C, artifact/serving weights khớp hash
  trước/sau; dataset snapshot giữ nguyên. Không tạo Proposed label thành ground truth.
  Chưa browser-test Safari/Firefox/mobile hoặc mọi action trên tất cả10 ảnh.

Review8013 đã cập nhật source, giữ server PID8756 để người dùng review. Server
test8014 PID45544 đã dọn. Không train/inference/download/cloud/paid API/commit/push.
Thay đổi local các task trước được giữ nguyên. Tiến trình `logs/task03d/PROGRESS.md`.

## Bước tiếp theo

**Đủ công cụ để người thật review10 ảnh; chưa đủ điều kiện train Student.** Còn9
unknown, các nhóm trùng/vật chồng nhau,35 disagreement candidates sau mapping,
tiny source, negative chưa xác minh và quyền ảnh cần người quyết định.0 approved.
Đề xuất03E: human review10 và ghi công sửa/thêm/xóa, thời gian; sau đó QA1–1 trên
reference đã duyệt. Chỉ cân nhắc Teacher/tile mới, mở rộng150 hoặc training khi
có task/phê duyệt riêng; không tự tiếp tục những bước đó từ báo cáo này.
