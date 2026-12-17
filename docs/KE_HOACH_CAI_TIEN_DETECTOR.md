# Kế hoạch cải tiến detector (16–18/12/2026)

**Mục tiêu của đồ án.** Hệ thống nhận một ảnh, khoanh từng vật rác (phát hiện), gán mỗi vật vào một trong 9 nhóm (phân loại), rồi Decision Engine chỉ thùng bỏ. Kế hoạch này chỉ cải tiến phần phát hiện và phân loại của YOLO. Decision Engine, giao diện và cách dùng giữ nguyên.

**Hạn chót:**
- 18/12: đóng băng model;
- 19/12: đóng băng tính năng;
- 22/12: đóng băng code;
- khoảng 26/12: bảo vệ.

Mọi lần train đều ghi vào `docs/TRAINING_LOG.md`.

## 1. Hiện trạng: các số đo đã có

| Model | Val đã khóa (267 ảnh) | Lề đường (122 ảnh) | Ảnh demo chụp cận (12 ảnh) |
|---|---|---|---|
| Đang chạy demo (YOLO26n, 640 px) | 0,264 | 0,119 | 11/12 |
| v5a (YOLO26n, 960 px) | 0,270 | 0,280 | 9/12 |
| v5b (YOLO26s, 960 px) | 0,295 | 0,351 | 3/12 |

Hai cột đầu là mAP50 tính theo `eval/run_eval.py`. Cột cuối đếm số ảnh có nhãn đúng, không phải mAP.

## 2. Vấn đề (đã kiểm chứng trên dữ liệu, 16/12)

1. **Thiếu ảnh chụp cận.**
   - Trong 6.258 box train của v4, chỉ 2% chiếm hơn 10% khung hình.
   - Diện tích vật (trung vị, so với khung hình): WaRP 2,9%, pLitterStreet 0,14%, TACO 0,5%.
   - Người dùng thật chụp cận bằng điện thoại, nên model càng học vật nhỏ ở xa thì càng nhận kém vật to ở gần.
2. **Model lớn bị overfit.** v5b (YOLO26s) có loss train giảm tới cuối, nhưng điểm val dừng tăng từ khoảng epoch 19. Với khoảng 2.500 ảnh, model nano khái quát tốt hơn và chạy nhanh hơn trên CPU (demo chạy CPU).
3. **Đánh giá có điểm mù.**
   - Không tập đã khóa nào có ảnh chụp cận, nên lỗi của v5b không lộ ra trong mAP.
   - Tập val đã khóa cũng là tập script train dùng để chọn checkpoint và dừng sớm, nên điểm báo cáo trên tập này bị lạc quan.
4. **Lớp ít dữ liệu:** nắp, giấy, đầu lọc thuốc lá, cốc. Nguồn chính của các lớp này là TACO, mà 291 ảnh TACO đã bị loại vì thiếu giấy phép.

## 3. Nguyên tắc

- **Sửa cách đo trước khi sửa model.** Tách riêng "tập chọn checkpoint" (cắt từ train) và "tập báo cáo" (đã khóa, không bao giờ dùng để chọn). Thêm một tập chụp cận đã khóa.
- **Mỗi lần train đổi ít yếu tố, ghi rõ đã đổi gì.** Dùng model YOLO26n, trọng số pretrained COCO, cùng seed 42.
- **Chỉ thay model demo khi đạt điều kiện ở mục 6.**
- **Dữ liệu ngoài** phải có box, có giấy phép rõ, và được lọc ảnh trùng với mọi tập đánh giá.

## 4. Các bước

| # | Việc | Người làm | Lệnh / đầu ra | Thời gian |
|---|---|---|---|---|
| 1 | Tải Drinking Waste (Kaggle, CC0): ảnh chai và lon chụp cận bằng điện thoại, box YOLO | Claude | `data/raw/drinking_waste/` + SHA-256 | 5 phút |
| 2 | Chia Drinking Waste: khoảng 150 ảnh làm **tập chụp cận đã khóa** `closeup_test_v1`; phần còn lại làm ứng viên train. Chia theo nhóm để các ảnh chụp cùng một vật không nằm ở hai bên. Lọc ảnh gần trùng (dHash) với mọi tập. | Claude | `scripts/build_waste_multisource_v5.py`, `eval/locks/closeup_test_v1.lock` | 15 phút |
| 3 | Dựng tập train v5 (chi tiết bên dưới bảng) | Claude | `data/processed/waste_multisource_v5` | cùng bước 2 |
| 4 | Đo các model đã có trên tập chụp cận để làm mốc so sánh: model demo, v5a, v5b | Claude | `eval/run_eval.py run ... --lock eval/locks/closeup_test_v1.lock` | 5 phút |
| 5 | Train **v6**: YOLO26n, 960 px, 80 epoch, dừng sớm sau 20 epoch không tiến bộ | Claude | `scripts/train_yolo_pilot.py ... --name yolo26n_v6_960`, chạy bằng `systemd-run` để không bị ngắt | khoảng 1,5 giờ |
| 6 | Đo v6 trên 3 tập đã khóa và 12 ảnh demo, cập nhật nhật ký | Claude | `docs/TRAINING_LOG.md` | 10 phút |
| 7 | Quyết định theo mục 6; nếu đạt thì đổi model demo theo mục 7 | Claude, nhóm duyệt | manifest, test, kiểm tra trên trình duyệt | 30 phút |
| 8 | **Song song (nhóm):** chụp ảnh rác chụp cận, ưu tiên nắp, cốc, giấy, carton, túi, đầu lọc; gắn nhãn ở `#/label` | Nhóm | `data/train_pool` | 16–17/12 |
| 9 | Nếu bước 8 có ít nhất khoảng 150 ảnh đã gắn nhãn trước tối 17/12: train **v7** = v6 + ảnh nhóm, so theo mục 6 | Claude | `yolo26n_v7_960` | khoảng 1,5 giờ |

**Tập train v5 (bước 3):**
- Toàn bộ train của v4: WaRP, TACO hợp lệ, pLitterStreet, ảnh đường phố không rác.
- Thêm khoảng 800 ảnh Drinking Waste: AluCan → `can`; Glass, PET, HDPEM → `bottle_jar`.
- Nhân đôi ảnh TACO, vì đây là nguồn chụp gần duy nhất có đủ 9 nhóm.
- **Tập chọn checkpoint** cắt 10% từ train theo từng nguồn, thay cho tập val đã khóa.

**Không làm trong đợt này** (ghi vào `HUONG_PHAT_TRIEN.md`):
- model lớn hơn;
- đổi taxonomy, ví dụ thêm lớp pin vào detector;
- tinh chỉnh tham số tăng cường dữ liệu;
- ensemble;
- TTA (suy luận với ảnh tăng cường).

## 5. Đo lường (cho mọi model)

| Tập | Ảnh | Đo cái gì | Ghi chú |
|---|---|---|---|
| `smoke_v3_val` (đã khóa) | 267 | Ảnh băng chuyền và TACO | Từ v6 không còn dùng để chọn checkpoint. Với các model cũ, số trên tập này lạc quan. |
| `plitter_test_v1` (đã khóa) | 122 | Rác lề đường, vật nhỏ | Cùng nguồn với dữ liệu train pLitterStreet, nhưng khác ảnh |
| `closeup_test_v1` (đã khóa, mới) | 160 | Chai và lon chụp cận | Chỉ đo 2 nhóm. **Ngoài nguồn** với v1.0, v4, v5a, v5b (train của chúng không có Drinking Waste), nên là bằng chứng thật cho các model này. **Cùng nguồn** với v6 (train v6 có Drinking Waste, khác vật): với v6 chỉ để tham khảo. |
| 12 ảnh demo | 12 | Kiểm tra nhanh trước khi demo | Không khóa. Được chọn khi đang dùng model cũ nên thiên về model cũ. Chỉ dùng để kiểm tra, không báo cáo như kết quả. |

Mỗi tập ghi: mAP50 kèm CI95, precision và recall từng lớp ở ngưỡng 0,25, recall vật nhỏ, tốc độ GPU. Thêm tốc độ CPU cho model định đưa vào demo.

## 6. Điều kiện thay model demo

1. Trên **mỗi** tập đã khóa, mAP50 không thấp hơn model demo quá 0,02. Riêng tập chụp cận và tập lề đường phải cao hơn.
2. Ảnh demo nhận đúng ít nhất 10/12.
3. CPU: trung vị dưới 100 ms mỗi ảnh.
4. Test backend, kể cả test có model thật (`--run-model-tests`), đều đạt.

Không đạt thì giữ model demo hiện tại. Kết quả vẫn ghi vào nhật ký để đưa vào báo cáo.

## 7. Đổi model và quay lại

- **Đổi model:**
  1. Tạo `models/registry/detector/v2.0` (`best.pt`, `pilot_summary.json`, `sha256.txt`, manifest).
  2. Sửa `backend/app/yolo_detector_manifest.json` và `DEFAULT_RUN` trong `backend/app/yolo_detector.py`.
  3. Chạy `pytest` (cả `--run-model-tests`), khởi động lại server, kiểm tra 12 ảnh demo trên trình duyệt.
  4. Ghi ADR vào `docs/DECISIONS.md`.
- **Quay lại model cũ:** `git checkout` hai file trên rồi khởi động lại server. Model v1.0 vẫn nằm nguyên ở `models/registry/detector/v1.0`.

## 8. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Phiên Claude kết thúc làm dừng train | Chạy bằng `systemd-run --user`; nếu vẫn bị dừng thì chạy tiếp bằng `--resume` |
| Drinking Waste toàn ảnh nền trơn, model học "nền trơn = chai" | Chỉ lấy khoảng 800 ảnh; theo dõi số báo nhầm trên tập lề đường và tập val |
| Tập chụp cận chỉ có chai và lon | Ghi rõ trong báo cáo; ảnh nhóm tự chụp (bước 8, 9) sẽ bù các nhóm còn lại |
| Không kịp 18/12 | Thứ tự dự phòng: **v7 → v1.0** (từ ADR D17; trước đó là v7 → v4_960 → v1.0). v5a không còn là dự phòng vì trượt điều kiện 1: cận cảnh 0,614 < 0,733 của v1.0 (bản trước của bảng này ghi sai là v5a đạt điều kiện 1). v4_960 là ứng viên được chọn **sau khi đã thấy điểm**, xem ADR D14. |

## 9. Dùng cho báo cáo

- **Lỗi đã biết của model demo v1.0** (ADR D17), cần ghi trong phần hạn chế. Mọi số đều đã đo ở D16/D17 hoặc mục 12:
  - ảnh demo 14: cốc bị nhận là lon (0,49, dưới ngưỡng nên thành REVIEW);
  - ảnh demo 04: nắp chai đạt 0,56 nhưng thành REVIEW;
  - ảnh 10, 11 (khay xốp, vòng nhựa): `other_litter`, luôn thành REVIEW;
  - cận cảnh: chai bị gọi là lon 7/142 lần, lon bị gọi là chai 2/40 lần. Cùng thùng ở Đà Nẵng nên không sai thùng;
  - lề đường: rất kém, mAP50 0,119, chỉ 5/182 vật được chỉ đúng thùng, 134 vật bị bỏ sót. Demo không nên dùng ảnh rác lề đường chụp xa.
- **Bài học: model đạt điều kiện mAP nhưng kém ở kết quả thùng** (ADR D16, D17).
  - v4_960 đạt cả 4 điều kiện viết trước (mAP trên 3 tập đã khóa, 10/12 ảnh demo, CPU, test), và không chỉ sai thùng lần nào. Nhưng độ tin cậy thấp hơn, nên Decision Engine (ngưỡng 0,50) trả REVIEW nhiều hơn, và người dùng nhận được ít câu trả lời hữu ích hơn trên ảnh chụp cận.
  - Điều kiện chỉ kiểm tra "sai thùng" là thiếu. Phải đo cả "đúng thùng", và đo trên cùng kiểu ảnh mà người dùng sẽ chụp.
  - Model được đổi rồi quay về trong cùng ngày.

| | v1.0 | v4_960 |
|---|---|---|
| mAP50 smoke / lề đường / cận cảnh | 0,264 / 0,119 / 0,733 | 0,245 / 0,280 / 0,781 |
| 4 điều kiện mAP và vận hành (mục 6) | (model gốc) | đạt cả 4 |
| 12 ảnh demo: đúng thùng / sai thùng / không ra thùng | 8 / 0 / 4 | 5 / 0 / 7 |
| Cận cảnh 182 vật: đúng thùng / sai / REVIEW / bỏ sót | 98 / 0 / 56 / 28 | 87 / 0 / 59 / 36 |
| Lề đường 182 vật: đúng thùng / sai / REVIEW / bỏ sót | 5 / 0 / 43 / 134 | 37 / 0 / 72 / 73 |

- **Số liệu chỉ kết luận được tới đâu:** chỉ mức tăng mAP ở lề đường là chắc chắn (CI95 tách hẳn). smoke và cận cảnh có CI95 chồng nhau. Điểm mAP và kết quả thùng có thể đi ngược nhau: v4_960 có mAP cận cảnh cao hơn nhưng chỉ đúng thùng ít hơn.

- Chương Thực nghiệm: bảng ở `docs/TRAINING_LOG.md` cùng `eval/training_runs.csv` để vẽ biểu đồ.
- Hai bài học nên viết:
  - **Chỉ số trên một tập đánh giá không đủ:** v5b có mAP cao nhất nhưng hỏng trên ảnh chụp cận.
  - **Dữ liệu quan trọng hơn kích thước model:** thêm ảnh lề đường làm mAP trên ảnh lề đường tăng từ 0,119 lên 0,280; đổi sang model lớn lại làm hỏng khả năng khái quát.

## 10. Kết quả đợt 16/12 (bước 1–7)

| Model | smoke (đã khóa) | đường phố | cận cảnh | 12 ảnh demo | CPU trung vị |
|---|---|---|---|---|---|
| Model demo v1.0 (n, 640) | 0,264 | 0,119 | 0,733 | 11/12 | 27 ms |
| v6 (n, 960, 80 epoch) | 0,179 | 0,271 | 0,993 | 9/12 | 37 ms |

**Quyết định (bước 7): giữ model demo v1.0, không đổi sang v6.** v6 trượt 2 trong 4 điều kiện ở mục 6: smoke thấp hơn 0,085 (cho phép 0,02) và 9/12 ảnh demo (cần ≥10). v6 sai 3 ảnh: nắp chai, vòng nhựa, cốc. Model demo cũng sai ảnh cốc.

Cách đọc số liệu:
- **Cận cảnh 0,993 bị thổi phồng.** Train và test cùng nguồn Drinking Waste. Các ảnh test là vật khác nhưng cùng phông nền và cùng cách chụp. Thước đo đúng cho ảnh chụp cận là 12 ảnh demo chụp thật, và trên đó v6 không tốt hơn model demo.
- **Smoke của các run trước được lợi.** Model demo, v4, v5a và v5b đều chọn checkpoint trên chính tập smoke (val của v3). v6 là run duy nhất được chấm smoke trên dữ liệu chưa từng dùng, nên một phần mức giảm 0,085 là do cách đo cũ.
- **Đường phố tăng thật:** từ 0,119 lên 0,271, nhờ dữ liệu pLitterStreet.

Còn thiếu ảnh chụp cận của các nhóm nắp, cốc, vòng nhựa, giấy và túi. Ảnh tải về không có loại này (Drinking Waste chỉ có chai và lon), nên bước 8 (nhóm tự chụp và gắn nhãn) là cách duy nhất còn lại để cải thiện trước 18/12. Nếu không có ảnh nhóm thì không có v7; khi đó chọn giữa v4_960 và v1.0 (mục 12, ADR D14).

## 11. Chẩn đoán v6 (16/12, không train)

Lệnh: `scripts/diag_selection_leak.py`, `scripts/diag_smoke_per_source.py`. Hai script chạy trên bản sao của tập đã khóa và chỉ dùng để chẩn đoán. Số đo bằng ultralytics val, có thể lệch vài phần nghìn so với `eval/run_eval.py` (v6: 0,170 so với 0,179).

### Đã xác minh

1. **Tập chọn checkpoint của v6 bị rò rỉ.** Tập này được chia ngẫu nhiên theo từng ảnh, nên ảnh val và ảnh train lấy từ cùng một video hoặc băng chuyền:
   - pLitterStreet: 94/109 ảnh val có ảnh train cách ≤60 khung hình trong cùng video, 49 ảnh cách ≤10 khung.
   - WaRP: 42/100 ảnh val có ảnh train chụp cách ≤60 giây trên cùng camera; 46/100 có dHash ≤10 so với train.
   - Hậu quả: điểm val dùng để chọn checkpoint lên tới 0,386, trong khi smoke chỉ 0,179.
   - Không có rò rỉ ở các nguồn khác: bản TACO nhân đôi chỉ nằm trong train, còn Drinking Waste không có ảnh nào trong val.
   - **smoke_v3_val sạch:** ảnh WaRP gần nhất trong train cách trung vị khoảng 15,5 giờ, không ảnh nào cách ≤60 giây.
2. **Ánh xạ class của Drinking Waste đúng.** Mỗi tiền tố tên file chỉ có đúng một id (AluCan 0, Glass 1, HDPEM 2, PET 3). Đã xem bằng mắt 16 ảnh có vẽ box, đều đúng. Mỗi ảnh chỉ có một vật trên nền sàn hoặc thảm trơn.
3. **Lợi thế do chọn checkpoint trên smoke có đo được, nhưng nhỏ.** Với v5a, smoke đạt 0,265 ở `best.pt` (epoch 47, chọn trên smoke) và 0,230 ở `last.pt` (epoch 67), tức chênh khoảng 0,035. Với v6, `best.pt` 0,170 và `last.pt` 0,159.
4. **v6 vẫn kém v5a khi so công bằng:** `last.pt` 0,230 so với 0,159, tụt ở cả hai nguồn.

   | smoke mAP50 | Tất cả (267) | WaRP (200) | TACO (55) |
   |---|---|---|---|
   | v1.0 best | 0,268 | 0,334 | 0,280 |
   | v5a best | 0,265 | 0,403 | 0,296 |
   | v5a last | 0,230 | 0,393 | 0,228 |
   | v6 best | 0,170 | 0,315 | 0,160 |
   | v6 last | 0,159 | 0,316 | 0,147 |
5. **Phần tụt nằm ở các lớp có rất ít đối tượng.** smoke là trung bình của 9 lớp. AP50 từ v5a best sang v6 best:
   - paper: 0,163 → 0,020 (9 đối tượng);
   - cup: 0,236 → 0,114 (8);
   - can: 0,380 → 0,147 (54);
   - bag: 0,322 → 0,179 (20).

   bottle_jar gần như không đổi: 0,710 → 0,658 (382 đối tượng).
6. **v6 nhầm lon thành chai.** Ma trận nhầm lẫn trên smoke, với 54 lon: v5a nhận đúng 34 lon, 6 lon bị gọi là chai. v6 chỉ đúng 15, có 15 lon bị gọi là chai và 11 lon bị bỏ sót.
7. **Các cặp run tách được từng yếu tố:**
   - Độ phân giải, cùng dữ liệu v4: `v4_640` so với `v4_960`. smoke 0,221 → 0,245, đường phố 0,271 → 0,280, ảnh demo 7 → 10/12. Hai run chạy cùng số epoch đặt trước, nhưng `v4_640` dừng sớm ở epoch 28 (tốt nhất epoch 18), còn `v4_960` vẫn tăng đến epoch 29. CI95 hai bên chồng nhau.
   - Dữ liệu, cùng 640 px: v1.0 (dữ liệu v3) so với `v4_640` (dữ liệu v4). smoke 0,264 → 0,221, đường phố 0,119 → 0,271, ảnh demo 11 → 7/12. Điểm yếu của cặp này: v1.0 train trên máy Windows khác, không còn `args.yaml`.
   - **v5a so với v6: các yếu tố lẫn vào nhau.** Cùng 960 px, nhưng khác cả dữ liệu (thêm Drinking Waste, nhân đôi TACO, bớt 10% train cho tập chọn checkpoint), khác cách chọn checkpoint và khác độ dài train (67 so với 80 epoch). Không tách được phần nào do Drinking Waste, phần nào do nhân đôi TACO.
   - Mọi so sánh trên chỉ dựa trên một seed (42).

### Giả thuyết (chưa kiểm chứng, cần thêm run để tách)

- **H1:** 500 ảnh chai sạch của Drinking Waste làm lệch ranh giới chai/lon theo hướng "vật hình trụ đứng riêng thì là chai", gây ra việc nhận lon thành chai ở mục 6. Còn ngược với điều này: Drinking Waste cũng có 300 lon.
- **H2:** Nhân đôi TACO làm model học thuộc 278 ảnh TACO (tương đương khoảng 160 lượt qua mỗi ảnh). Dấu hiệu: TACO trên smoke tụt từ 0,228 xuống 0,147 so với v5a last, dù TACO được nhân đôi.
- **H3:** Bớt 10% train (246 ảnh) cho tập chọn checkpoint, cộng với độ lệch của một seed duy nhất, có thể giải thích một phần mức tụt. Các lớp paper và cup có dưới 10 đối tượng nên dao động rất lớn.

## 12. Đo v4_960 làm ứng viên dự phòng (16/12, không đổi model demo)

v4_960 được chọn làm ứng viên **sau khi đã thấy điểm** của mọi run, và checkpoint của nó được chọn trên chính tập smoke (epoch 29/30). Vì vậy số smoke của nó hơi lạc quan; xem ADR D14.

| Điều kiện (mục 6) | v1.0 | v4_960 | Đạt? |
|---|---|---|---|
| smoke mAP50 (CI95) | 0,264 (0,209–0,348) | 0,245 (0,199–0,327) | Có: thấp hơn 0,019, trong ngưỡng 0,02 (sát ngưỡng) |
| Lề đường mAP50 | 0,119 (0,093–0,184) | 0,280 (0,229–0,424) | Có: cao hơn |
| Cận cảnh mAP50 (ngoài nguồn với cả hai) | 0,733 (0,669–0,805) | 0,781 (0,719–0,845) | Có: cao hơn, nhưng CI95 chồng nhau |
| 12 ảnh demo, qua backend `/api/yolo/detect` | 11/12 (sai 14 cốc) | 10/12 (sai 06 hộp giấy → túi, 14 cốc → không thấy) | Có: đủ 10 |
| CPU trung vị (90 ảnh, 30 mỗi tập khóa, tính cả đọc ảnh) | 23 ms | 44 ms | Có: < 100 ms |
| `pytest --run-model-tests` trong worktree tạm trỏ v4_960 | — | 248 đạt, 20 bỏ qua (đều là test MobileNet cũ thiếu checkpoint); 7 test model đạt | Có |

Nhầm lon và chai (ma trận nhầm lẫn của ultralytics val, chỉ để chẩn đoán):

| | smoke: lon → chai (54 lon) | smoke: chai → lon | cận cảnh: lon → chai (40 lon) | cận cảnh: chai → lon (142 chai) |
|---|---|---|---|---|
| v1.0 | 12 | 2 | 2 | 7 |
| v4_960 | 9 | 3 | 0 | 13 |

Đo thêm smoke để chẩn đoán (ultralytics val): v4_960 `best.pt` 0,244 (WaRP 0,389, TACO 0,243); `last.pt` 0,240 (WaRP 0,388, TACO 0,251). best và last gần như bằng nhau, nên lợi thế do chọn checkpoint trên smoke ở run này nhỏ.

Từng lớp so với v1.0 (AP50, theo `eval/run_eval.py`):
- **smoke:** tăng ở bottle_jar, can, carton, other_litter; giảm ở cup (8 đối tượng), cap_lid, bag, paper (9), cigarette. Các lớp giảm đều có ít đối tượng.
- **Lề đường:** tăng ở mọi lớp có đối tượng; bag 0,303 → 0,586.
- **Cận cảnh:** chai 0,787 → 0,802, lon 0,679 → 0,760. Nhưng v4_960 hay gọi chai là lon hơn (precision lớp lon 0,604 → 0,484).

**Đánh giá:** v4_960 đạt cả 4 điều kiện của mục 6 khi đã đo đủ. Điểm yếu: smoke sát ngưỡng, các lớp nhỏ (nắp, cốc, túi) kém hơn trên smoke, và đúng 10/12 ảnh demo. **Đã đổi model demo sang v4_960 ngày 16/12 (ADR D16), rồi quay về v1.0 cùng ngày vì kết quả thùng trên ảnh chụp cận kém hơn (ADR D17).**

## 13. Gắn nhãn theo nhóm và train v7 (từ 16/12 tối)

**Các tập gắn nhãn trên trang `#/label`:** mỗi người một tập. Ảnh là Garbage Dataset v12 (MIT), nhóm khoanh tay, nhãn gốc của bộ dữ liệu không dùng. Đã bỏ ảnh gần trùng giữa các tập và với tập test đã khóa hoặc ảnh demo.

| Tập | Ảnh |
|---|---|
| `train_pool/train` | 398 |
| `train_pool_2/train` | 243 |
| `train_pool_3/train` | 247 |
| `train_pool_4/train` | 245 |
| `train_pool_5/train` | 239 |
| `train_pool_6/train` | 240 |
| `train_pool_7/train` | 232 |
| `train_pool_8/train` … `train_pool_19/train` | 231, 224, 228, 225, 230, 218, 232, 217, 215, 220, 225, 223 (tổng 2.688) |
| `train_pool_20/train` … `train_pool_46/train` | khoảng 253 mỗi tập, tổng 6.832 (Garbage v34, ảnh rác ven đường; giấy phép chưa kiểm tra theo quyết định của người dùng, xem `docs/provenance/garbage_v34_platform.json`) |
| **Tổng** | **11.364** |

**Đã rút tập 20–46 tối 16/12.**
- Lý do:
  - Ảnh là đống rác ven đường ở Ấn Độ, chụp xa, mờ hoặc nén mạnh, nên khó tách từng vật.
  - 225/272 box đã gắn là một box `other_litter` lớn bao cả đống rác. Kiểu box này mâu thuẫn với detector theo từng vật.
- Các tập được chuyển sang `data/raw/garbage_v34_sets/`, không xóa và giữ nguyên nhãn. Trang gắn nhãn và v7b không dùng chúng.
- **Nguyên tắc gắn nhãn:** không nhận ra vật thì không khoanh. Không khoanh cả đống rác thành một box.

Thêm 1.000 ảnh vào các tập 4–7 theo yêu cầu ngày 16/12, sau đó bỏ ảnh gần trùng giữa cả 7 tập. Đêm 16/12 thêm toàn bộ 2.956 ảnh Garbage Dataset còn dùng được vào các tập 8–19, rồi bỏ 258 ảnh gần trùng với các tập trước. **Từ 16/12 mỗi tập có 11 lớp** (ADR D18): thêm `styrofoam` (Xốp) và `medical` (Rác y tế). Với khoảng 4.000 ảnh train, mỗi lần train v7 mất ước chừng 2,5–3 giờ (v6 với 3.283 ảnh mất 125 phút).

- **Thêm tập mới:**
  ```
  scripts/train_pool.py --set train_pool_4 init
  scripts/train_pool.py --set train_pool_4 import-external ...
  ```
  Ảnh nhóm tự chụp: dùng `prepare --session "<ngày nơi chụp>"`.
- Ảnh chưa gắn nhãn không được dùng.

**Train theo đợt (người dùng quyết định chiều 16/12):** thay vì chờ gắn xong hết mới train một lần, train ngay khi tập 1–19 đã gắn khoảng 80%, rồi train lại sau khi nhóm gắn tiếp từ 19h.
- **v7a:** `waste_multisource_v7a`, gồm train của v4 và 3.739 ảnh nhóm đã gắn. Có 5.518 ảnh train, 667 ảnh val chọn checkpoint, 11 lớp. Chưa có box `styrofoam` nào do nhóm gắn và chưa có box `medical` nào; 37 box xốp đến từ TACO. Run: `yolo26n_v7a_960`, bắt đầu 16:16.
- **Kết quả v7a** (xong 19:54, 80 epoch, 217 phút; `best.pt` ở epoch 62, sha256 `cb3715694923…`). Chấm theo D15 và so với v1.0:

  | Điều kiện D15 | v1.0 | v7a | Đạt? |
  |---|---|---|---|
  | 1. smoke_v3_val mAP50 (thấp hơn không quá 0,02) | 0,264 | 0,228 (−0,036) | Không |
  | 2. plitter_test_v1 mAP50 (lề đường) | 0,119 | 0,273 | Có |
  | 2. closeup_team_v1 | — | — | Chưa có tập |
  | 3. closeup_test_v1 mAP50 (chỉ tham khảo) | 0,733 | 0,826 | — |
  | 4. Ảnh demo nhận đúng nhóm (cần ≥10/12) | 11/12 | 7/12 | Không |
  | 5. CPU trung vị (cần <100 ms) | — | 35 ms | Có |
  | 6. pytest --run-model-tests | — | chưa chạy (chỉ cần khi triển khai) | — |
  | 7. Sai thùng (12 ảnh demo, cận cảnh, lề đường) | 0 | 0 | Có |
  | 8. Đúng thùng, 12 ảnh demo (không dưới 8) | 8 | 7 | Không |
  | 8. Đúng thùng, cận cảnh (không dưới 98/182) | 98 | 105 | Có |

  - Theo thùng, lề đường: v1.0 có 5 đúng thùng / 0 sai thùng / 43 REVIEW / 134 bỏ sót; v7a có 42 / 0 / 77 / 63.
  - Theo thùng, cận cảnh: v1.0 có 98 / 0 / 56 / 28; v7a có 105 / 0 / 40 / 37.
  - Kết quả thùng trên 12 ảnh demo đo offline (`model.predict` + Decision Engine); với v1.0 cách đo này cho 8/0/4, khớp với lần đo qua server.
  - Khoảng cách v7a–v4_960: smoke 0,228 so với 0,245; lề đường 0,273 so với 0,280; cận cảnh 0,826 so với 0,781; ảnh demo 7/12 so với 10/12.
  - Ảnh demo bị trượt: 04 nắp, 05 hộp carton và 10 khay xốp không thấy vật nào; 06 hộp giấy bị nhận là túi hoặc giấy; 14 cốc bị nhận là túi.
  - Trên smoke, phần giảm chủ yếu ở các lớp ít box: cup (8 box GT) 0,448 → 0,190, cap_lid 0,148 → 0,101, bag 0,300 → 0,220. Khoảng tin cậy 95% của hai model chồng lên nhau.
  - Trong ảnh nhóm đã gắn: cup chỉ có 58 box, cigarette 2 box, chưa có box styrofoam hay medical nào.
  - **Không đạt D15, giữ v1.0.** Scorecard: `eval/scorecards/scorecard_weights_20261216_195513.json`.
- **Batch (đo 16/12, ảnh 960 px, 1 epoch trên 25% dữ liệu v7a, RTX 4050 6 GB):**
  - batch 8: 100,6 giây, VRAM 3,4 GB;
  - batch 12: 83,6 giây (nhanh hơn 17%), VRAM 4,9 GB;
  - batch 16: 105,9 giây, VRAM 5,7 GB (sát trần nên chậm hơn).
  - v7b dùng `--batch 12`. Ultralytics cộng dồn gradient đến 64 ảnh nên cách học gần như không đổi so với v7a.
- **Đêm 16/12 (người dùng giao toàn quyền đến 10h15):**
  - **v7b:** dữ liệu `waste_multisource_v7b` gồm v4 train, 3.912 ảnh nhóm đã gắn và 2 bộ Roboflow có sẵn nhãn (CC BY 4.0, chỉ dùng để train).
    - Bộ đầu lọc thuốc lá: 1.135 ảnh.
    - Bộ rác thải Việt Nam: 498 ảnh, gồm Xốp, Rác y tế, túi, khăn giấy.
    - Tổng 7.143 ảnh train và 848 ảnh val chọn checkpoint. Train batch 12, bắt đầu 21:13.
  - **v7c:** giống v7b, nhưng chỉ giữ 50% ảnh nhóm gắn mà không có lớp hiếm (`--pool-keep 0.5`, bỏ 1.683 ảnh). Còn 5.628 ảnh train.
    - Thí nghiệm này kiểm tra giả thuyết: ảnh nền trơn làm kết quả trên ảnh demo và smoke kém đi.
    - Cách trộn được chọn sau khi đã thấy kết quả test của v7a. Cần ghi rõ điều này trong báo cáo.
  - **v7c dừng lúc 4h49 ngày 17/12 theo yêu cầu của người dùng**, ở epoch 63/80 (val chọn checkpoint mAP50-95 0,489). Chưa chấm. Có thể train tiếp bằng `--resume` rồi chạy `scripts/eval_v7_candidate.sh yolo26n_v7c_960 v7c`.
  - **Kết luận 17/12 (ADR D19):** v7c đã train đủ 80 epoch và đã chấm (kém v7b, có 2 vật sai thùng). Người dùng tự thử cả 3 model v7: gần như không nhận ra vật. **Chốt v1.0 làm model demo.**
  - Mỗi run tự được chấm bằng `scripts/eval_v7_candidate.sh`. Kết quả nằm ở `eval/candidates/<run>/` và `eval/scorecards/scorecard_<run>.json`.
  - Nguồn đã xem nhưng bỏ, kèm lý do: `docs/provenance/roboflow_labelled_2026_12_16.json`.
- **Đợt sau:** dựng với `--out data/processed/waste_multisource_v7b`, train run `yolo26n_v7b_960`. Mỗi đợt ghi vào `docs/TRAINING_LOG.md`, đánh giá theo D15 và so với v1.0. Chỉ đổi model demo khi người dùng duyệt.

**Dựng dữ liệu v7** (ADR D15): `scripts/build_waste_multisource_v7.py`.
- Dữ liệu gồm train của v4 và mọi ảnh đã gắn nhãn trong `train_pool*`. Không dùng Drinking Waste, không nhân đôi TACO.
- Tập chọn checkpoint lấy 10% số nhóm ở mỗi nguồn:
  - WaRP theo camera, ngày và giờ chụp;
  - pLitterStreet theo video;
  - ảnh nhóm tự chụp theo buổi chụp;
  - ảnh ngoài theo từng ảnh.
- Script bỏ mọi ảnh trùng hoặc gần trùng với tập đã khóa và với ảnh demo.
- Đã chạy thử với 0 ảnh nhóm: không nhóm nào nằm cả hai phía train và val. Bỏ 5 ảnh của v4 vì gần trùng ảnh đã khóa: 4 ảnh TACO, 1 ảnh WaRP. Ngưỡng dHash ≤ 4 có thể báo nhầm với ảnh nền trơn.

**Lệnh, khi có ít nhất 150 ảnh đã gắn nhãn:**
```
backend/.venv-linux/bin/python scripts/build_waste_multisource_v7.py --dry-run   # đếm ảnh đã gắn
backend/.venv-linux/bin/python scripts/build_waste_multisource_v7.py
systemd-run --user --unit=train-v7 --working-directory=$PWD backend/.venv-linux/bin/python scripts/train_yolo_pilot.py \
  --data data/processed/waste_multisource_v7/dataset.yaml --name yolo26n_v7_960 --model yolo26n.pt \
  --imgsz 960 --epochs 80 --patience 20 --batch 8 --workers 0
```

**Sau khi train:** đo theo D15:
- smoke, lề đường, cận cảnh (bằng `eval/run_eval.py`);
- 12 ảnh demo;
- kết quả thùng: `scripts/diag_bins_lockset.py`, và 12 ảnh demo qua server;
- CPU;
- `pytest --run-model-tests`.

So với v1.0. Đổi model demo chỉ khi người dùng duyệt.
