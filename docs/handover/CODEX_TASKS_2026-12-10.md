# Giao việc cho Codex (10/12/2026)

Đọc `AGENTS.md`, `docs/handover/AGENT_RULES.md`, ADR D10–D12 trong `docs/DECISIONS.md` trước khi làm. Mốc: model freeze 18/12, feature freeze 19/12. Không train, không push lên `main` khi chưa được người dùng duyệt; mỗi việc một commit trên nhánh riêng.

## Ranh giới bắt buộc

- **Không gán nhãn, không gợi ý box, không sửa nhãn cho bất kỳ tập test nào**: `data/vn_selfshot_test/`, `data/openvocab_test/` (cả `dev/` lẫn `test/`), PlastOPol test (`plastopol_test_*`), `test_hazard_v1`. Nhãn test chỉ do người gán. Với các tập này Codex chỉ được chạy `check`/`lock`/`baseline` và báo lỗi định dạng, không đề xuất nội dung nhãn.
- Nhãn Codex tạo chỉ dành cho **dữ liệu train**, luôn ở trạng thái `pending` trong workspace review (`scripts/teacher_student`, `--purpose train`), chỉ dùng sau khi người duyệt `approved`.
- Ảnh trùng hash với ảnh trong bất kỳ lock nào bị loại (`scripts/train_yolo_pilot.py: refuse_evaluation_sets` đã chặn khi train; kiểm tra luôn khi nhập).
- Chỉ dùng nguồn có giấy phép đã xác minh trong `docs/datasets.md`. Ảnh có mặt người rõ hoặc biển số: bỏ.

## Việc 1. Hoàn tất tính năng góp ý nhãn (của Codex, đang chưa commit)

- Commit các thay đổi hiện có (`FeedbackPanel.jsx`, `feedback.mjs`, `decision_routes.py`, `ResultView.jsx`, `ClassifyPage.jsx`, `DisplayPage.jsx`, `demo.css`, tests, `API_CONTRACT.md`) trên nhánh `feat/label-feedback`.
- Chạy đủ: `backend/.venv-linux/bin/python -m pytest -q`, `npm --prefix frontend test`, `lint`, `build`.
- Thêm ADR ngắn (D13) cho định dạng `meta.feedback` và quy tắc `never_train` cho ảnh mẫu.

## Việc 2. Hàng đợi góp ý → ứng viên train

`data/contributions/` có 22 bản ghi (14+ có `meta.feedback`, do người dùng thật gửi trong buổi demo 05/12).

- Viết `scripts/contributions_to_review.py`: đọc các bản ghi có `feedback`, **bỏ** bản ghi `never_train`, chuyển `annotations` (box chuẩn hóa xyxy) thành `hint_boxes` của một pool manifest, rồi `queue-pool --purpose train`.
  - `correction` → box với nhãn người dùng chọn; `missed` → box mới; `not_waste` → ghi chú cho người duyệt, không thành box.
  - Nhãn taxonomy v2 giữ nguyên; `custom_label` ghi vào `raw_label`, `class_id` để trống cho người duyệt chọn.
- **Gắn cờ quyền riêng tư**: bản ghi có chú thích nhắc người ("con người", "người") → `flags: ["privacy_review"]`, người duyệt quyết định xóa.
- Báo cáo: số bản ghi, số box theo loại, số bị loại và lý do.

## Việc 3. Gán nhãn trước (pre-label) dữ liệu train ngoài, chờ người duyệt

Chỉ sau khi người dùng duyệt danh sách nguồn. Gợi ý thứ tự (giấy phép CC BY 4.0, xem `docs/datasets.md`):

1. pLitterStreet: chỉ các ảnh có nhãn ánh xạ sạch (`scripts/map_external_labels.py --map configs/label_maps/plitterstreet.yaml`, policy `drop-image`, 1.405 ảnh). Cần tải `images.zip` (13,7 GB): hỏi người dùng trước.
2. KNR-PET-7, TUD-HCMC: chỉ khi người dùng muốn thêm bối cảnh Việt Nam vào train; cần viết file ánh xạ tương ứng.

Với mỗi nguồn: nhập vào workspace review `--purpose train`, chạy Teacher (`propose-local`) để đề xuất box bổ sung, báo cáo số ảnh/box/lớp. **Không export, không train.**

## Việc 4. Công cụ hỗ trợ người gán nhãn test (không đụng nội dung nhãn)

- Chuẩn bị máy cho nhóm: lệnh mở Label Studio cục bộ (venv riêng) với cấu hình nhãn 9 nhóm (`vn_selfshot_test`) và 18 khái niệm (`openvocab_test`), import ảnh **trống nhãn**, tắt mọi pre-annotation/ML backend; export YOLO vào đúng thư mục.
- Viết hướng dẫn 1 trang cho nhóm (tiếng Việt) trong `docs/LABEL_STUDIO_SETUP.md`.

## Báo lại

Mỗi việc: nhánh, commit, kết quả test, số liệu, và việc gì cần người dùng quyết định. Việc nào không xong trước 17/12 thì ghi vào `docs/HUONG_PHAT_TRIEN.md`.
