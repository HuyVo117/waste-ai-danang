# Đánh giá nhánh nhận diện mở rộng (Grounding DINO)

**Trạng thái (05/12/2026): chưa có kết quả.** Tập `data/openvocab_test/` mới chỉ có cấu trúc thư mục, chưa có ảnh và nhãn gán tay. Vì vậy chưa có con số nào về độ chính xác của nhánh này. Cấu hình demo vẫn giữ nguyên như ADR D9: prompt gốc, nhãn gộp, ngưỡng box chung 0,25.

Lệnh `eval/run_openvocab_eval.py run` sẽ ghi đè file này bằng kết quả đo thật.

## Sẽ đo những gì

- **Bốn cấu hình:** {prompt gốc, prompt có thêm lớp mồi} × {nhãn gộp như demo, nhãn theo cụm có điểm cao nhất}.
- **Lớp mồi:** `wooden lattice`, `stone pillar`, `floor tile`, `wall`, `fence`.
- **Theo từng lớp, ở các ngưỡng box 0,20 đến 0,50 (bước 0,05):**
  - precision, recall và F1, kèm khoảng tin cậy Wilson 95%;
  - AP50, nội suy 101 điểm, khớp box khi IoU ≥ 0,5;
  - số box báo nhầm trên mỗi ảnh âm.
- **Ngưỡng riêng từng lớp:** chọn trên tập dev theo F1, rồi đo trên tập test.
- **Cổng giai đoạn 4:** precision trên test của các lớp cồng kềnh (chăn nệm, nội thất, xe đạp, vali) phải ≥ 0,7.
- **Thời gian mỗi ảnh** trên GPU.

Cách gán nhãn: `docs/OPENVOCAB_TEST_GUIDE.md`. Lý do của các lựa chọn trên: ADR D10 trong `docs/DECISIONS.md`.

<!-- image-sources:start -->
## Nguồn ảnh

- Ảnh nhóm tự chụp: 0 ảnh từ 0 session (dev 0, test 0).
- Ảnh từ dataset ngoài: chưa có.

Tập test chỉ có ảnh nhóm tự chụp. Danh sách nguồn không được dùng vì rò rỉ dữ liệu pretrain: `docs/OPENVOCAB_TEST_GUIDE.md`.
<!-- image-sources:end -->
