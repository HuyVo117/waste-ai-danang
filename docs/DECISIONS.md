# Architecture & Technical Decisions (DECISIONS.md)

Tài liệu này lưu trữ các Quyết định Kiến trúc & Kỹ thuật quan trọng (Architecture Decision Records - ADR) của dự án.

---

### ADR-001: Chiến lược phân nhánh Git theo tính năng (Feature-based Branching)
- **Bối cảnh**: Nhóm có 3 thành viên (Bảo, Huy, Minh) luân phiên sử dụng chung một máy tính Windows.
- **Quyết định**: Sử dụng cấu trúc nhánh theo tính năng thay vì đặt tên nhánh theo tên cá nhân:
  - `main`: Nhánh tích hợp mã nguồn ổn định.
  - `feature/frontend`: Giao diện React + Vite.
  - `feature/ai-model`: Mô hình PyTorch và xử lý dữ liệu.
  - `feature/backend-api`: FastAPI backend và Knowledge Base.
- **Lý do**:
  - Tránh nhầm lẫn khi một thành viên hỗ trợ sang mảng khác.
  - Phù hợp với chuẩn phát triển phần mềm chuyên nghiệp (Git Flow / GitHub Flow rút gọn).
  - Giữ lịch sử commit của từng mảng tính năng độc lập, dễ dàng code review và merge.

---

### ADR-002: Lựa chọn phiên bản Python 3.13 cho AI & Backend — *Superseded (01/12/2026)*
> Dự án đã chuyển sang Ubuntu; backend dùng `backend/.venv-linux` (Python 3.14, PyTorch 2.14.1+cu126). Xem `docs/LOCAL_SETUP.md`.

- **Bối cảnh**: Máy tính đã cài đặt sẵn cả Python 3.13.16 và Python 3.14.4.
- **Quyết định**: Sử dụng Python 3.13.16 để tạo môi trường ảo `.venv` cho backend và AI.
- **Lý do**:
  - PyTorch chính thức đã phát hành bản pre-built hỗ trợ CUDA cho Python 3.13.
  - Python 3.14 là phiên bản quá mới, nhiều thư viện khoa học dữ liệu (Torchvision, OpenCV, Scikit-learn...) chưa có bản binary wheel ổn định trên Windows.

---

### ADR-003: Phân tách logic nhận diện AI và Cơ sở tri thức tái chế
- **Bối cảnh**: Hệ thống vừa phải nhận diện loại rác vừa phải đưa ra hướng dẫn phân loại và tái chế theo quy chuẩn môi trường.
- **Quyết định**: Mô hình AI chỉ dự đoán nhãn rác (ví dụ: `plastic`, `paper`, `glass`...) kèm điểm tin cậy. Toàn bộ logic hướng dẫn phân loại, làm sạch và mẹo tái chế được quản lý trong Knowledge Base riêng (dưới dạng JSON/Database).
- **Lý do**:
  - Quy chuẩn phân loại rác có thể thay đổi hoặc mở rộng theo từng địa phương mà không đòi hỏi phải huấn luyện lại mạng nơ-ron (tiết kiệm thời gian và tài nguyên tính toán).
  - Tách bạch trách nhiệm (Separation of Concerns): AI lo thị giác máy tính, Backend lo tra cứu tri thức và nghiệp vụ.

---

### ADR-004: Quản lý Dataset và Model Weights bên ngoài Git
- **Bối cảnh**: Repository dự án là Public trên GitHub. Giới hạn kích thước file của GitHub là 100MB và repo công khai không nên chứa dữ liệu thô quá nặng.
- **Quyết định**: Đưa toàn bộ file trọng số (`*.pt`, `*.pth`, `*.onnx`) và thư mục dữ liệu (`data/`, `dataset/`) vào `.gitignore`.
- **Lý do**:
  - Giữ cho repository nhẹ, thời gian clone/pull nhanh chóng.
  - Trọng số mô hình và dataset sẽ được chia sẻ nội bộ qua Google Drive hoặc lưu trữ đám mây chuyên dụng khi cần.
- **Sửa đổi 01/12/2026 (theo thực tế)**: trước ngày này weights chỉ còn 1 bản, không có bản trên Google Drive. Từ nay model nằm trong `models/registry/<task>/<version>/` kèm `sha256.txt`; `scripts/backup_artifacts.sh` sao chép ra từng đích rồi kiểm tra lại SHA-256 tại đích. Đã có: SSD thứ 2 (ổ D:). Còn thiếu: Google Drive qua `rclone` và ổ ngoài (quy tắc 3-2-1).

---

### ADR-005: Quản lý xác thực và danh tính tác giả trên máy dùng chung
- **Bối cảnh**: 3 thành viên dùng chung máy tính nhưng cần commit đúng tên mình và push bằng tài khoản GitHub cá nhân.
- **Quyết định**:
  - Không sửa `git config --global` bừa bãi. Khi đổi ca, thành viên cấu hình tên tác giả cục bộ trong repo:
    `git config user.name "Tên Tác Giả"` và `git config user.email "email@example.com"`.
  - Phân định rõ: `user.name` chỉ là chữ ký commit; quyền push lên GitHub dựa trên tài khoản đã được mời làm Collaborator trong repository settings.

---

## Kế hoạch v2 (01/12/2026)

Nguồn: `docs/Kế hoạch huấn luyện, đánh giá & nghiên cứu mô hình AI phân loại rác (v2).md`.

### D1: YOLO là model phát hiện chính; MobileNet 6 lớp ngừng phát triển
- **Ngày giảng viên đồng ý**: TBD (nhóm điền sau).
- **Bối cảnh**: ảnh rác thực tế thường có nhiều vật, nhiều vật liệu; một nhãn cho cả ảnh không chỉ ra vật nào vào thùng nào. Checkpoint `mobilenetv3_best.pth` đã mất.
- **Quyết định**: Ultralytics YOLO (baseline YOLO26n) phát hiện từng vật thể. Code MobileNet/SSDLite giữ ở dạng legacy, không khôi phục, không xóa.
- **Thay cho**: phần mô hình MobileNet trong `PROJECT_SPEC` bản tháng 10 (repo không có ADR MobileNet riêng).

### D2: Đầu ra cuối vẫn là 6 vật liệu + thùng rác
- **Quyết định**: giữ yêu cầu cốt lõi của đề tài (*ảnh → vật liệu → thùng*), đạt được qua tầng vật liệu và Decision Engine thay vì classifier toàn ảnh. 6 vật liệu: nhựa, giấy & bìa, kim loại, thủy tinh, thực phẩm, còn lại; pin là luồng nguy hại riêng. Bám theo Khoản 1 Điều 75 Luật BVMT 2020 và hướng dẫn 9368/BTNMT-KSONMT.

### D3: Không train lại trước khi các tập test được đóng băng
- **Quyết định**: chỉ train v2 khi `test_cross_v1`, `test_local_v1`, `test_negative_v1`, `test_hazard_v1` đã có file `.lock` (SHA-256) được commit. `eval/run_eval.py` từ chối chạy nếu hash lệch. Hạn đóng băng: 07/12/2026.

### D4: Hệ thống được phép trả lời "chưa chắc"
- **Quyết định**: mọi vật kết thúc ở `ACCEPT`, `CONFIRM`, `REVIEW` hoặc `HAZARD`. `CONFIRM`/`REVIEW` là tính năng, chấm theo coverage–accuracy và tỉ lệ lỗi nghiêm trọng, không chấm bằng một accuracy duy nhất. Ngưỡng chọn trên `val_dev`.

### D5: Bỏ mục tiêu chung mAP50 ≥ 0,80
- **Quyết định**: thay bằng các cổng G0–G6 (mục 6 của kế hoạch v2) và mục tiêu theo từng lớp, có thể chỉnh **một lần** sau baseline chính thức 08–10/12, trước khi train v2. Thay cho mục tiêu trong `AI_IMPROVEMENT_PLAN`.

### D6: Model phải qua scorecard và review trước khi lên demo
- **Quyết định**: mỗi ứng viên chạy `eval/run_eval.py` trên mọi test đã khóa, xuất `scorecard.json`, review theo mục 7 của kế hoạch; kết quả ghi thành mục `MLR-xxx` trong file này.

### D7: Taxonomy v2 — 11 nhóm vật thể
- **Ngày chốt**: 01/12/2026. File: `configs/taxonomy_v2.yaml`.
- **Quyết định**: giữ 9 nhóm cũ (điều chỉnh) và thêm đúng 2 nhóm mới: `medical`, `styrofoam`. Pin không phải lớp detector (classifier riêng); phóng xạ không phải lớp detector (chỉ hướng dẫn trong knowledge base).
- **Sửa ánh xạ so với v1**: `Paper bag` → giấy; `Tissues` → rác khác; `Foam cup` → xốp; `Toilet tube` → carton. Với ánh xạ v1, túi giấy sẽ được hướng dẫn bỏ thùng nhựa và giấy ăn đã dùng bỏ thùng giấy.
- **Dữ liệu train**: dùng toàn bộ 785 ảnh TACO có license (715 ảnh không có license vẫn bị loại). Với 309 ảnh TACO đang có trong train v3, cốc (36), giấy (26), xốp (38) dưới ngưỡng 50 vật thể; với 785 ảnh là 85, 63, 80. ID lớp đánh lại: checkpoint v1 không tương thích taxonomy v2.
- **Rác y tế, rủi ro đã biết**:
  - TACO chỉ có 2 găng tay có license. Nguồn chính là Roboflow `periysami/medical-waste` **v1** (CC BY 4.0), nhưng đó là **bộ classification, không có bounding box**: box phải do Teacher gợi ý và người duyệt, không tạo box giả bao trọn ảnh. Bỏ lớp `medicine`. Bộ có ảnh augmentation (hậu tố `.rf.*`), phải gom theo ảnh gốc trước khi chia split.
  - **Domain gap**: ảnh Roboflow chụp trên nền sạch, khác rác ngoài đường. Kết quả trên ảnh Roboflow không được dùng để kết luận năng lực thực địa.
  - **Yêu cầu bắt buộc**: `test_hazard_v1` phải có ≥ 30 ảnh rác y tế **thực địa ngoài trời**, từ nguồn khác mọi nguồn train. Thiếu thì báo cáo ghi rõ "chưa đánh giá được rác y tế ngoài trời" và lớp `medical` không bao giờ dẫn tới `ACCEPT`.
  - **Phiên bản Roboflow (cập nhật 01/12)**: dùng **v1**, không dùng v2. v2 được xuất ở dạng **ảnh xám** (`grayscale=true`): nếu lớp `medical` là lớp duy nhất toàn ảnh xám, detector có thể học "ảnh xám = rác y tế" thay vì hình dạng vật. v1 vẫn bị Roboflow kéo giãn về 640×640, tăng tương phản và xoay 90°; nhiều ảnh khẩu trang/găng tay là ảnh stock chụp dưới nước.
  - **Khử trùng lặp** (`scripts/dedupe_roboflow_medical.py`, tóm tắt ở `docs/provenance/medical_waste_unique_v1_summary.json`): gom theo tên ảnh gốc trước `.rf.`, rồi gộp ảnh gần trùng (dHash ngang và dọc đều ≤ 4, xét cả 4 hướng xoay), đã kiểm bằng mắt. Còn **564 găng tay, 961 khẩu trang, 571 bơm/kim tiêm, 2 ảnh có cả găng tay và khẩu trang** (tổng 2.098, từ 3.250 file). Bộ gốc có 18 nhóm ảnh trùng nằm ở 2 split khác nhau của Roboflow, nên **không dùng split của Roboflow**; chia lại theo nhóm.

### D8: Luật phân loại theo thành phố, thêm Nagasaki và Yokkaichi (05/12/2026)

- **Bối cảnh:** nhóm cung cấp 2 tờ hướng dẫn phân loại rác của Nhật Bản (Nagasaki 長崎市, ảnh rõ; một tờ của khu 県地区 mà tên thành phố **suy luận** là Yokkaichi từ mã vùng 059). Cùng một vật có thể vào thùng khác nhau giữa hai thành phố.
- **Quyết định:** tách hẳn tầng "vật gì" (detector + Decision Engine, không đổi) khỏi tầng "thùng nào" theo thành phố. Mỗi thành phố một file `configs/cities/<id>.yaml` (thùng, danh mục vật, ánh xạ nhóm detector → vật hoặc một câu hỏi). Không gộp các thành phố.
  Đà Nẵng (Luật BVMT 2020) **giữ là mặc định** của đồ án; Nagasaki và Yokkaichi là lựa chọn thêm trên giao diện.
- **Quy tắc:** các chốt an toàn không phụ thuộc thành phố (độ tin cậy thấp, vật nhỏ, ảnh mờ, nhóm "rác khác", ghi đè pin) giữ nguyên. Mục ghi `[?]` trong bản chép tờ hướng dẫn trả **chưa rõ kèm lý do**, không đoán. Vật nhiều vật liệu (chai PET) trả từng phần với thùng riêng.
  Thuộc tính model chưa xuất được (`is_packaging`, `is_clean`, loại giấy…) được **hỏi người dùng**; train model ra các thuộc tính này là hướng phát triển.
- **Kiểm thử:** toàn bộ bảng xung đột giữa hai thành phố (mục 3 của tờ quy tắc) là test bắt buộc trong `backend/tests/test_city_rules.py`.
- **Giới hạn:** detector hiện chỉ nhận rác nhỏ (9 nhóm v1); vật cồng kềnh, đồ điện, bình xịt, bóng đèn… chỉ tra được theo tên. Tên Yokkaichi và các mục `[?]` cần đối chiếu bản gốc.

### D9: Nhánh nhận diện mở rộng (Grounding DINO) chạy kèm YOLO (05/12/2026)

- **Bối cảnh:** ảnh thật của người dùng (đống nệm, tủ, xe đạp) không ra vật nào vì detector chỉ học 9 nhóm rác nhỏ. Người dùng chọn chạy model mở rộng **kèm YOLO cho mọi ảnh**.
- **Quyết định:** Grounding DINO tiny (cùng artifact đã ghim hash của Teacher, chỉ đọc file trên máy) chỉ được hỏi 18 khái niệm **ngoài** 9 nhóm (`configs/open_vocab_v1.yaml`); bỏ khung trùng hoặc nằm trong khung YOLO. Mỗi vật nó tìm ra là **gợi ý**: khung nét đứt, hỏi "Có phải X không?", chỉ chỉ thùng sau khi người dùng xác nhận (Đà Nẵng: hướng dẫn chung cho đồ cồng kềnh, điện tử, nguy hại; Nagasaki, Yokkaichi: vật trong tờ hướng dẫn hoặc "chưa rõ").
- **Không** dùng nhánh này để tính điểm detector, chọn ngưỡng hay thay detector; chưa được đánh giá trên tập test nào. Lỗi hoặc thiếu artifact thì không thêm vật nào và ghi rõ trạng thái; tắt bằng `WASTE_OPEN_VOCAB=0`.
- **Chi phí:** khoảng 0,4–0,5 s/ảnh trên RTX 4050 (lần đầu ~3 s để nạp), khoảng 5 s trên CPU; cần `backend/requirements-openvocab.txt` (transformers 4.57.1, cùng phiên bản với Teacher).

### D10: Quy trình đánh giá nhánh mở rộng: ngưỡng riêng từng lớp, lớp mồi, cách gán nhãn (05/12/2026)

- **Bối cảnh:** nhánh D9 chưa được đo. Trên ảnh người dùng gửi, phên gỗ bị gọi là "bàn" và cột đá bị gọi là "xô". Nhãn gộp của Grounding DINO lấy cụm đứng đầu, nên chuỗi "fluorescent tube stone pillar" ra **bóng đèn 0,52**. Giai đoạn 1 của kế hoạch 05/12 yêu cầu đo precision, recall và AP50 theo từng lớp, chọn ngưỡng riêng, và thử negative prompt.
- **Tập đo:** `data/openvocab_test/`, gồm `dev/` và `test/`, nhãn YOLO **gán tay**, không bao giờ dùng để train. Phải khóa hash (`eval/run_openvocab_eval.py lock`) trước khi chạy. Ngưỡng chọn trên dev theo F1, số liệu báo trên test. Thiếu dev thì script vẫn chạy nhưng ghi rõ "lạc quan". Lý do: chọn ngưỡng ngay trên tập báo cáo sẽ làm số liệu đẹp hơn thực tế.
- **Bốn cấu hình được đo từ hai lần suy luận** (prompt gốc, prompt có lớp mồi), mỗi lần ghép với nhãn gộp hoặc nhãn theo cụm có xác suất token cao nhất:
  - Lớp mồi gồm `wooden lattice`, `stone pillar`, `floor tile`, `wall`, `fence`.
  - Box có nhãn là lớp mồi bị bỏ, nhưng vẫn tham gia NMS, nên che box vật yếu hơn ở cùng chỗ.
  - Ngưỡng riêng từng lớp được áp **sau** NMS: box yếu vẫn giữ chỗ, để không đẩy một lớp khác lên ở cùng vị trí.
- **Demo không đổi:** `configs/open_vocab_v1.yaml` để `labeling: merged`, `use_negative_prompt: false`, `class_box: {}`.
  - Kiểm chứng: với các giá trị này, `detect` cho ra đúng các box như commit `c779ebf` trên ảnh thật, và prompt giữ nguyên từng ký tự.
  - Đổi sang cấu hình được đề xuất chỉ là sửa 3 khóa này, và chỉ làm sau khi người dùng duyệt `docs/eval_openvocab.md`.
- **Cổng giai đoạn 4 (chưng cất):** precision trên test ≥ 0,7 ở cả 4 lớp cồng kềnh (chăn nệm, nội thất, xe đạp, vali), mỗi lớp ≥ 10 vật. Lớp nào thiếu vật thì ghi "thiếu dữ liệu", không tính là đạt.
- **Chưa đo:** bước bỏ box trùng YOLO và bước người dùng xác nhận. Đây là số của riêng nhánh mở rộng.
- **Bổ sung (05/12/2026):**
  - Mỗi ảnh mang một session (buổi chụp hoặc địa điểm), ghi trong `data/openvocab_test/manifest.json`. Một session chỉ được nằm ở một phần: dev hoặc test.
  - Ảnh từ dataset ngoài (`import-external`) chỉ được vào dev và bắt buộc có giấy phép và link. Nhãn gốc của dataset không được dùng; nhóm gán lại.
  - Dataset nằm trong dữ liệu pretrain của Grounding DINO bị từ chối. Vì vậy tập test chỉ gồm ảnh nhóm tự chụp.

### D11: Tự xác định thành phố cho bộ luật, xử lý ngay trên máy người dùng (05/12/2026)

- **Thứ tự nguồn, dừng ở nguồn đầu tiên cho ra kết quả:**
  1. vị trí của máy, chỉ khi người dùng bấm "Dùng vị trí của tôi";
  2. GPS trong EXIF của ảnh, đọc từ file gốc trên trình duyệt trước khi nén;
  3. ô chọn thành phố.

  Ô chọn luôn hiển thị, và một lựa chọn bằng tay thắng cả hai nguồn kia. Bấm lại nút vị trí là một yêu cầu mới, nên nó thắng lựa chọn tay trước đó.
- **Đổi thành phố không chạy lại model** (duyệt 05/12):
  - Server giữ phân tích chưa gắn thành phố (vật, box, nhóm, vật liệu, tín hiệu pin, quyết định gốc) trong RAM 3 giờ, theo `analysis_id`.
  - Khi đổi thành phố, chỉ tầng luật chạy lại để ánh xạ thùng (`POST /analyses/{id}/city`). Có test kiểm rằng YOLO, Grounding DINO và nhánh pin không bị gọi lần nào.
  - Chống race:
    - Trong lúc một ảnh đang được chuẩn bị hoặc phân tích thì không ánh xạ lại, vì request của ảnh đó đã mang thành phố lấy từ GPS của nó.
    - Kết quả về muộn mà thuộc thành phố cũ thì được ánh xạ lại đúng một lần.
    - Phản hồi cũ bị bỏ khi đã có ảnh mới.
    - Đã thử trên Chrome: ảnh thứ hai có GPS đổi thành phố thì chỉ có một lần chạy model.
- **Đổi tọa độ ra thành phố hoàn toàn offline, trên trình duyệt:**
  - Dùng polygon ranh giới hành chính của OpenStreetMap: Đà Nẵng **sau sáp nhập 01/07/2025, gồm cả Quảng Nam cũ**, Nagasaki-shi và Yokkaichi-shi.
  - Polygon được rút gọn khoảng 300 m và lưu ở `configs/city_regions.json` (ODbL; ghi công trên giao diện).
  - Đã kiểm 27 điểm mốc, gồm các địa phương giáp ranh: Lăng Cô, Dung Quất, Togitsu, Nagayo, Suzuka, Kuwana…
  - Lúc chạy không gọi dịch vụ nào. File chỉ được dựng lại bằng tay qua `scripts/build_city_regions.py`.
  - Ngoài vùng hỗ trợ thì báo "chưa có bộ quy định cho khu vực này" và đưa người dùng về ô chọn.
- **Giữ ranh giới Đà Nẵng sau sáp nhập** (người dùng duyệt 05/12):
  - Vị trí trong Quảng Nam cũ áp dụng luật TP Đà Nẵng, kèm ghi chú "Đang áp dụng quy định của TP Đà Nẵng; khu vực Quảng Nam cũ có thể còn quy định chuyển tiếp." Ghi chú hiện ở thanh thành phố và ngay trên kết quả.
  - Vùng này lấy từ ranh giới lịch sử của tỉnh Quảng Nam trên OSM (relation 1891352, `boundary=historic`), lưu trong `areas.former_quang_nam`. Đã kiểm 13 điểm hai bên ranh giới cũ, như Hòa Xuân và Điện Ngọc.
  - Ghi chú chỉ hiện khi vị trí (của máy hoặc trong ảnh) quyết định thành phố. Nếu người dùng tự chọn Đà Nẵng thì không hiện, vì không biết họ đang ở đâu.
  - Polygon đã rút gọn khoảng 300 m, nên trong dải đó quanh ranh giới cũ ghi chú có thể hiện hoặc không hiện sai.
- **Quyền riêng tư:**
  - Tọa độ chỉ tồn tại trong lời gọi hàm, không vào state, không lưu, không gửi đi. Chỉ lưu `city_id` (localStorage `waste-city`).
  - Ảnh tải lên đã được nén lại bằng canvas nên không còn EXIF.
  - `/api/decision/contribute` mã hóa lại ảnh trước khi lưu, nên không còn EXIF hay GPS. Trước đây route này lưu nguyên byte gốc, kể cả GPS. Route cũng bỏ mọi khóa giống tọa độ trong `meta`.
  - Giao diện ghi rõ vị trí được dùng để làm gì.
- **Giới hạn:**
  - Trình duyệt chỉ cấp vị trí trên HTTPS hoặc localhost, nên điện thoại truy cập qua `http://IP-LAN` phải chọn tay. **Quyết định 05/12: không làm HTTPS cho điện thoại.** Demo GPS trên laptop qua localhost (kịch bản trong `docs/LOCAL_SETUP.md`), điện thoại chọn tay. Mục này đã ghi vào `docs/HUONG_PHAT_TRIEN.md`.
  - iOS và Android thường xóa GPS khi chọn ảnh qua trình duyệt.
  - Điện thoại đã ghép đôi luôn theo thành phố của màn hình lớn.
  - Không đoán quốc gia từ nội dung ảnh: phần StreetCLIP/GeoCLIP đã bị bỏ theo yêu cầu ngày 05/12.

### D12: Dữ liệu đường phố và đo domain shift, chưa train lại (05/12/2026)

- **Kiểm kê dataset** (`docs/datasets.md`):
  - Giấy phép được đọc tại nguồn gốc.
  - Bộ nào không ghi giấy phép hoặc không xác minh được thì không tải: MJU-Waste, TrashBox, Drinking Waste, TrashCan, bản gộp detect-waste.
  - pLitterStreet (CC BY 4.0, lề đường Đông Nam Á) mới chỉ tải annotation.
  - **Chưa xác minh được bộ ảnh rác đường phố chụp tại Việt Nam có giấy phép rõ ràng.** README của pLitterStreet nhắc Cần Thơ, nhưng bản phát hành không có thư mục đó.
  - Bổ sung ngày 05/12 (nhánh `data-search`): có 3 bộ CC BY 4.0 chụp ở Việt Nam nhưng ở bối cảnh khác. KNR-PET-7 chụp chai PET ở nhà máy tái chế. TUD-HCMC (Zenodo 17387612) và bộ 4TU chụp rác nổi và lục bình trên sông Sài Gòn. Giấy phép và địa điểm của TUD-HCMC và 4TU đã kiểm lại tại nguồn. Chưa nhập ảnh nào.
- **Ánh xạ lớp** (`scripts/map_external_labels.py`, `configs/label_maps/`):
  - Mỗi lớp nguồn được khai báo tường minh: ánh xạ sang một trong 9 nhóm, hoặc bỏ kèm lý do. Số bị bỏ được đếm.
  - Không còn dồn mặc định vào `other_litter` như `prepare_taco_pilot.py`.
  - Vật nguy hại hoặc có thể là rác y tế (pin, bình xịt, kính vỡ, khẩu trang, găng tay), rác hữu cơ và các lớp chung chung ("litter", "Unlabeled litter") đều bị bỏ.
  - Ảnh có vật bị bỏ thì bỏ cả ảnh (mặc định), vì vật không có box sẽ thành "nền" khi train.
- **`vn_selfshot_test`:**
  - Ảnh nhóm tự chụp ở Việt Nam, gán tay theo 9 nhóm. Manifest ghi session và nơi chụp (cấp phường/quận, không ghi tọa độ). GPS bị xóa khi nhập ảnh.
  - Dùng chung `eval/handlabel.py` với `openvocab_test`.
  - Chỉ có phần test, không nhận dataset ngoài, và **không bao giờ dùng để train hay chỉnh ngưỡng**. `scripts/train_yolo_pilot.py` từ chối thư mục này và mọi ảnh trùng hash với ảnh đã khóa.
  - Khi gán nhãn, `other_litter` chỉ dùng cho rác nhìn rõ là gì mà ngoài 8 nhóm kia.
- **Baseline:**
  - Model chính v1.0 đo trên `smoke_v3_test`: mAP50 0,225 (CI95 0,186–0,323), 11 ảnh, không phải số chính thức. Tập Việt Nam chưa có ảnh.
  - `eval/vn_selfshot.py baseline` chạy model trên cả hai tập trong một lần, cùng cấu hình.
- **Train lại** chỉ khi người dùng duyệt. Model mới chỉ thay bản demo khi tốt hơn trên `vn_selfshot_test` mà không tụt trên test gốc, đo bằng cùng lệnh `baseline`.
- **Mốc cứng:** đóng băng tính năng ngày 19/12. Việc nào không xong trước 17/12 thì ghi vào `docs/HUONG_PHAT_TRIEN.md`.

### D13: Góp ý gắn nhãn từ người dùng (05–11/12/2026)

- Trên kết quả, người dùng có thể sửa nhãn một vật (`correction`), khoanh vật bị bỏ sót (`missed`) hoặc đánh dấu "không phải rác" (`not_waste`). Góp ý được gửi kèm ảnh qua `/api/decision/contribute`, và chỉ gửi khi người dùng đánh dấu đồng ý.
- Server kiểm tra trước khi ghi: box chuẩn hóa xyxy trong [0, 1], nhãn thuộc taxonomy v2 hoặc `battery` hoặc `custom` kèm tên. Mỗi lần gửi được lưu thành một bản ghi riêng.
- Ảnh vẫn bị xóa EXIF và GPS. Bản ghi mang `never_test`. Góp ý trên ảnh mẫu mang thêm `never_train`.
- Góp ý chỉ là **ứng viên nhãn train**: phải qua người duyệt trong workspace review trước khi dùng, và không bao giờ vào tập test. Ảnh có người cần duyệt quyền riêng tư.

### D14: v4_960 là ứng viên dự phòng được chọn sau khi đã thấy điểm (16/12/2026)

- Sau khi v6 trượt, `yolo26n_v4_960` được đề xuất làm ứng viên thay model demo. Đề xuất này **được đưa ra sau khi đã thấy điểm** của mọi run trên các tập đã khóa, nên là lựa chọn hậu nghiệm, không phải giả thuyết đặt trước.
- Checkpoint của v4_960 được chọn trên chính `smoke_v3_val` (epoch 29/30). Số smoke của nó (0,245) vì vậy hơi lạc quan. `last.pt` (epoch 30) cho 0,240 theo ultralytics val, nên mức lạc quan này nhỏ.
- `closeup_test_v1` là tập **ngoài nguồn** với v4_960 vì train v4 không có Drinking Waste. Mức cận cảnh 0,781 so với 0,733 của v1.0 vì vậy là bằng chứng thật, nhưng chỉ cho chai và lon, và CI95 hai bên chồng nhau.
- Số đo đầy đủ ở mục 12 của `docs/KE_HOACH_CAI_TIEN_DETECTOR.md`: đạt cả 4 điều kiện của mục 6.
- Đổi model demo chỉ khi người dùng duyệt, theo mục 7 của kế hoạch. Thứ tự dự phòng lúc này là v7 → v4_960 → v1.0. Đã thay ở D17: v7 → v1.0.

### D15: Điều kiện thay model demo cho v7, ghi trước khi train (16/12/2026)

- **Chỉ train v7 khi** `data/train_pool` có ít nhất 150 ảnh nhóm đã gắn nhãn trước tối 17/12.
- **Dữ liệu:**
  - train của v4 cộng ảnh đã gắn nhãn tay trong `data/train_pool`;
  - không dùng Drinking Waste, không nhân đôi TACO (H1–H3 chưa kiểm chứng, xem `docs/HUONG_PHAT_TRIEN.md`).
  - **Bổ sung 16/12, người dùng duyệt:** ảnh thật hay ảnh mạng đều được, miễn là nhóm gắn nhãn tay.
    - `train_pool` nhận thêm ảnh dataset ngoài có giấy phép rõ ràng, chỉ để train, bằng `scripts/train_pool.py import-external`. Lệnh này bỏ ảnh gần trùng với mọi tập đã khóa và với ảnh demo.
    - Đã nhập 399 ảnh Garbage Dataset v12 (MIT), xem `docs/provenance/garbage_dataset_gd_v12.json`.
    - Ảnh không được gắn nhãn thì không dùng để train.
  - **`closeup_team_v1` chỉ lấy từ ảnh nhóm tự chụp** (origin `own`), không bao giờ lấy từ ảnh ngoài. Nếu không có ảnh nhóm tự chụp thì không có tập này, và điều kiện 2 phần `closeup_team_v1` không đánh giá được. Khi đó cần người dùng quyết định trước khi train.
- **Tập chọn checkpoint:** chia theo nhóm, trước mọi bước nhân đôi:
  - WaRP theo camera và cửa sổ 1 giờ;
  - pLitterStreet theo video;
  - ảnh nhóm theo vật hoặc cảnh.
- **Tập test `closeup_team_v1`:**
  - khoảng 1/3 ảnh nhóm, chia theo vật hoặc cảnh;
  - loại ảnh gần trùng (dHash) với mọi tập và với 12 ảnh demo;
  - khóa trước khi train.
- **Cấu hình giống hệt v4_960:** YOLO26n pretrained COCO, 960 px, seed 42. Chỉ khác ảnh nhóm và cách chia tập chọn checkpoint.
- **Trước khi train:** đo v1.0 và v4_960 trên `closeup_team_v1`.
- **Điều kiện thay**, so với **v1.0** (model demo; sửa ngày 16/12 sau D17. Bản trước so với v4_960):
  1. smoke không thấp hơn quá 0,02;
  2. lề đường và `closeup_team_v1` phải cao hơn;
  3. `closeup_test_v1` chỉ để tham khảo;
  4. ảnh demo đúng ít nhất 10/12;
  5. CPU trung vị dưới 100 ms;
  6. `pytest --run-model-tests` đạt;
  7. đo theo thùng (Đà Nẵng, cách đo của D16/D17): **không có vật nào bị chỉ sai thùng**;
  8. số lần chỉ đúng thùng trên 12 ảnh demo và trên tập cận cảnh (`closeup_test_v1`, cùng cách ghép box) **không thấp hơn v1.0** (8/12 và 98/182).
- **Báo kèm:**
  - CI95 và bảng từng lớp;
  - mức chênh giữa v7 và v4_960, tức ảnh hưởng của ảnh nhóm (hai run chỉ khác nhau ở ảnh nhóm);
  - kết quả thùng trên tập lề đường, chỉ để ghi lại.

### D16: Đổi model demo sang v4_960 (16/12/2026)

- **Quyết định:** người dùng duyệt đổi detector demo từ v1.0 (`yolo26n_multisource30_v1`, 640 px) sang `yolo26n_v4_960` (YOLO26n, 960 px, SHA-256 `5f206528…52af`). Lý do: v4_960 đạt cả 4 điều kiện viết từ trước (mục 6 kế hoạch; số đo ở mục 12). Giữ v1.0 lúc này là đổi luật sau khi đã thấy kết quả. Lưu ý từ ADR D14: v4_960 được chọn sau khi đã thấy điểm.
- **Kiểm tra thêm trước khi đổi: đo theo thùng.** Theo luật Việt Nam (Đà Nẵng, mặc định của demo):
  - Các cặp hay bị nhầm nằm cùng thùng. `can` và `bottle_jar` cùng thùng `recyclable` (kim loại, nhựa). `carton` và `bag_film_wrapper` cùng `recyclable` khi sạch, và cùng chuyển sang `other` khi dính thức ăn.
  - **Điều kiện đổi:** v4_960 không được chỉ sai thùng nhiều hơn v1.0 quá 1 ảnh demo. Đạt: cả hai đều 0.
  - Với tờ hướng dẫn Nhật (Nagasaki, Yokkaichi, ADR D8), các nhóm này thuộc mục khác nhau, nhưng phần lớn ở trạng thái CONFIRM (hỏi người dùng). Chưa đo theo thùng cho hai thành phố này.

| Đo theo thùng (Đà Nẵng) | v1.0 | v4_960 |
|---|---|---|
| 12 ảnh demo qua `/api/decision/analyze`: đúng thùng / sai thùng / không chỉ thùng | 8 / 0 / 4 | 5 / 0 / 7 |
| Cận cảnh, 182 vật (box khớp IoU ≥ 0,5): đúng thùng / sai thùng / REVIEW / bỏ sót | 98 / 0 / 56 / 28 | 87 / 0 / 59 / 36 |
| Ảnh demo có nhãn đúng (qua backend) | 11/12 | 10/12 |
| smoke / lề đường / cận cảnh mAP50 | 0,264 / 0,119 / 0,733 | 0,245 / 0,280 / 0,781 |
| CPU trung vị | 23 ms | 44 ms |

  Cách tính:
  - "Đúng thùng" tính khi Decision Engine chỉ đúng thùng, giả định người dùng trả lời CONFIRM là vật sạch.
  - REVIEW (độ tin cậy dưới 0,50, `other_litter`, box quá nhỏ) không chỉ thùng: hệ thống báo cần người kiểm tra, không tính là sai thùng.
  - Ảnh 10 (khay xốp) đúng là thùng `other`; ảnh 11 (vòng nhựa) đúng là `recyclable`. Cả hai được model nhận là `other_litter`, nên với cả hai model đều thành REVIEW.
- **Cái giá phải chấp nhận:** v4_960 không chỉ sai thùng nhiều hơn, nhưng **chỉ ra thùng ít hơn** vì độ tin cậy thấp hơn. Trên ảnh demo, 06 (hộp giấy), 07 và 08 (túi) chỉ đạt 0,26–0,38, dưới ngưỡng 0,50, nên thành REVIEW. Trên tập cận cảnh, số vật được chỉ đúng thùng giảm từ 98 xuống 87, số bị bỏ sót tăng từ 28 lên 36.
- **Cách đọc số liệu:**
  - Chỉ lề đường tăng rõ: CI95 tách hẳn (0,093–0,184 so với 0,229–0,424).
  - smoke và cận cảnh có CI95 chồng nhau, nên chỉ kết luận được là "không kém đi".
- **Lỗi đã biết của model demo v4_960:**
  - ảnh 06: hộp giấy đựng nước bị nhận là túi (`bag_film_wrapper`, 0,36);
  - ảnh 14: cốc không được phát hiện;
  - tập cận cảnh: gọi chai là lon 13/142 lần (v1.0: 7/142). Cùng thùng ở Đà Nẵng, nên không sai thùng.
- **Các bước đã làm** (mục 7 kế hoạch):
  1. tạo `models/registry/detector/v2.0` (`best.pt`, `pilot_summary.json`, `environment.txt`, `results.csv`, manifest, `sha256.txt`; hash đã kiểm);
  2. sửa `backend/app/yolo_detector_manifest.json` (model_id, hash, imgsz 960, dataset hash) và `DEFAULT_RUN` trong `backend/app/yolo_detector.py`;
  3. `pytest --run-model-tests`: 248 đạt, 20 bỏ qua (test MobileNet cũ thiếu checkpoint), 7 test model đạt;
  4. khởi động lại `demo-server`. `/api/yolo/capabilities` báo `yolo26n_v4_960@5f2065287cd0`, artifact đã xác minh. 12 ảnh demo qua server đang chạy cho 10/12 nhãn đúng. Phiên làm việc không có công cụ điều khiển trình duyệt, nên bước kiểm tra trên trình duyệt chưa làm bằng tay.
- **Quay lại v1.0:**
  ```
  git checkout fdde809 -- backend/app/yolo_detector_manifest.json backend/app/yolo_detector.py
  systemctl --user restart demo-server
  ```
  Hoặc chép `models/registry/detector/v1.0/yolo_detector_manifest.json` đè lên manifest và đặt lại `DEFAULT_RUN = ROOT / 'runs/waste_pilot/yolo26n_multisource30_v1'`. Weights v1.0 vẫn nằm nguyên ở `runs/` và `models/registry/detector/v1.0`.
- **Chưa đổi:**
  - `demo_set/replay/*.json` vẫn là kết quả ghi bằng v1.0;
  - comment "Current detector" trong `configs/decision_engine_v1.yaml` chưa sửa, vì không sửa Decision Engine (hash cấu hình).
  - Bộ artifact gửi cho bạn trong nhóm (`dev_artifacts_v0.1.0`) chưa có v4_960.

### D17: Quay model demo về v1.0 (16/12/2026)

- **Quyết định:** người dùng yêu cầu quay detector demo về v1.0 (`yolo26n_multisource30_v1`, 640 px). Lệnh đã chạy:
  ```
  git checkout fdde809 -- backend/app/yolo_detector_manifest.json backend/app/yolo_detector.py
  systemctl --user restart demo-server
  ```
  Registry `models/registry/detector/v2.0` (v4_960) được giữ nguyên, không xoá.
- **Lý do:** v4_960 cho kết quả thùng kém hơn trên ảnh chụp cận, vốn là cách người dùng thật chụp:
  - 12 ảnh demo: số ảnh đúng thùng giảm từ 8 xuống 5;
  - tập cận cảnh: số vật đúng thùng giảm từ 98 xuống 87 trên 182 vật, số vật bỏ sót tăng từ 28 lên 36.
- **Thiếu sót của điều kiện cũ:**
  - Điều kiện đổi ở D16 chỉ kiểm tra *sai thùng* (cả hai model đều 0), không kiểm tra *số lần chỉ đúng thùng*.
  - Một model chỉ ra thùng ít hơn vẫn qua được điều kiện đó, dù người dùng nhận được ít câu trả lời hữu ích hơn.
  - Điều kiện cho v7 (D15) đã bổ sung phần này.
- **Không chỉnh ngưỡng tin cậy** (0,50 của Decision Engine) để bù cho v4_960: không có tập sạch để chọn ngưỡng. Các tập đã khóa chỉ dùng để báo cáo; chọn ngưỡng trên chúng là dùng tập test để chỉnh model.
- **Kiểm tra sau khi quay về:**
  - `/api/yolo/capabilities` báo `yolo26n_multisource30_v1@dc8f481be166`, artifact đã xác minh;
  - `pytest --run-model-tests`: 248 đạt, 20 bỏ qua (test MobileNet cũ thiếu checkpoint), 7 test model đạt;
  - 12 ảnh demo qua server đang chạy (`/api/decision/analyze`, Đà Nẵng): 8 đúng thùng / 0 sai thùng / 4 không ra thùng, khớp với lần đo trước.
- **Đo thêm theo thùng, chỉ ghi lại, không dùng để quyết định** (`scripts/diag_bins_lockset.py`):

| 182 vật có thùng đúng xác định | Đúng thùng | Sai thùng | REVIEW | Bỏ sót | Báo nhầm vẫn ra thùng* |
|---|---|---|---|---|---|
| Lề đường, v1.0 | 5 | 0 | 43 | 134 | 7 |
| Lề đường, v4_960 | 37 | 0 | 72 | 73 | 6 |
| Cận cảnh, v1.0 | 98 | 0 | 56 | 28 | 14 |
| Cận cảnh, v4_960 | 87 | 0 | 59 | 36 | 16 |

  \* Box không khớp vật nào trong nhãn nhưng vẫn được chỉ thùng.

  Ngoài 182 vật trên, tập lề đường còn 11 vật `other_litter`. Nhóm này không có một thùng đúng duy nhất, và cả hai model đều bỏ sót cả 11.

  Ở lề đường, v4_960 tốt hơn hẳn (37 so với 5). Ở ảnh chụp cận, v1.0 tốt hơn. Demo dùng ảnh chụp cận, nên giữ v1.0.
- **Thứ tự dự phòng:** v7 (chỉ khi đạt D15) → v1.0.

## D18 — Thêm 2 lớp gắn nhãn cho v7: `styrofoam`, `medical` (16/12/2026)

- **Bối cảnh:** người dùng thấy 9 nhóm của detector v1 chưa đủ cho lượng dữ liệu đang gắn nhãn, và yêu cầu thêm lớp.
- **Quyết định:**
  - Chỉ thêm 2 nhóm đã có trong taxonomy v2 (D7) và trong Decision Engine.
  - Hai lớp được nối vào cuối danh sách, nên id 0–8 và các nhãn đã gắn vẫn đúng.

  | id | Lớp | Gồm | Decision Engine (đã có sẵn) |
  |---|---|---|---|
  | 9 | `styrofoam` (Xốp) | hộp, khay, cốc, mảnh xốp | rác khác |
  | 10 | `medical` (Rác y tế) | khẩu trang, găng tay, bơm hoặc kim tiêm | HAZARD |
- **Áp dụng:**
  - `classes.txt` của mọi tập `data/train_pool*` có 11 lớp. Danh sách nằm ở `CLASSES` trong `scripts/train_pool.py`.
  - Trang `#/label` hiện tên tiếng Việt của hai lớp mới.
  - `scripts/build_waste_multisource_v7.py` dựng dữ liệu 11 lớp. Trong train của v4 có 38 box xốp TACO: Foam cup (trước là `cup`), Foam food container và Styrofoam piece (trước là `other_litter`). Script đổi 38 box này sang `styrofoam` theo chú thích gốc của TACO; cả 38 đều khớp chính xác.
  - Dữ liệu v4 không có box rác y tế: ảnh có khẩu trang hoặc găng tay đã bị bỏ khi dựng v4. Vì vậy mọi box `medical` sẽ đến từ ảnh nhóm gắn tay.
- **Đánh giá:**
  - Các tập đã khóa vẫn 9 lớp và không sửa.
  - `eval/run_eval.py` gộp dự đoán `styrofoam` và `medical` vào `other_litter` trước khi so với nhãn 9 lớp (`MERGE`, `class_remap`; làm ngày 16/12).
    - Thứ tự lớp khác, hoặc có lớp lạ ngoài hai lớp này, thì script vẫn từ chối.
    - Scorecard ghi `merged_into_lock_classes`.
    - Số Ultralytics val tham chiếu không gộp lớp.
    - Model 9 lớp cho kết quả như trước: v1.0 trên smoke_v3_test vẫn đạt mAP50 0,2252.
  - Cốc xốp trong tập khóa mang nhãn `cup`. Khi v7 nhận đúng là xốp, việc gộp sẽ tính thành sai lớp, nên kết quả v7 ở lớp `cup` có thể thấp hơn thực tế. Cần ghi điều này khi báo cáo.
- **Khi triển khai** (chỉ khi người dùng duyệt v7 theo D15):
  - adapter `object_groups_v1` của Decision Engine cần ánh xạ thêm `styrofoam` và `medical`;
  - manifest detector cần 11 lớp.
- **Rủi ro:**
  - `medical` có ít ảnh, nên có thể học kém. Đây không phải detector y tế đã kiểm chứng; hướng dẫn y tế vẫn dựa trên báo cáo của người dùng (xem AGENTS.md).
  - Xốp trắng trên nền trơn dễ nhầm với giấy.

## D19 — Chốt v1.0 làm model demo cho buổi bảo vệ (17/12/2026)

- **Quyết định:** giữ `yolo26n_multisource30_v1` (v1.0) làm model demo và chốt model theo mốc 18/12. Không đổi sang v7a, v7b hay v7c.
- **Căn cứ 1, số đo theo D15** (chi tiết ở `docs/KE_HOACH_CAI_TIEN_DETECTOR.md` §13 và `docs/TRAINING_LOG.md`):
  - cả ba model v7 chỉ nhận đúng 7/12 ảnh demo, trong khi v1.0 nhận đúng 11/12;
  - số ảnh demo được chỉ đúng thùng: v7 có 7, v1.0 có 8;
  - v7c còn chỉ sai thùng 2 vật ở tập chụp cận.
- **Căn cứ 2, người dùng tự thử ngày 17/12:**
  - Người dùng chụp vật cận, rõ, qua 4 server chạy song song. Cổng 8000 chạy v1.0; cổng 8001–8003 chạy v7a, v7b, v7c từ một bản sao code tạm chỉ dùng để thử, không đưa vào repo.
  - Kết luận của người dùng: ba model v7 gần như không nhận ra vật nào, chỉ v1.0 nhận tốt.
  - Điều này khớp với số đo: ở ngưỡng tin cậy 0,25, v7b chỉ tìm thấy 52% vật trên ảnh chụp cận, v7c 39%, còn v1.0 64%.
- **Ghi vào báo cáo:**
  - v7b có mAP50-95 cao nhất ở lề đường (0,199 so với 0,067) và chụp cận (0,615 so với 0,510).
  - Tuy vậy nó trượt ảnh demo và khi dùng thật. mAP là trung bình trên mọi ngưỡng tin cậy, nên không thay được phép thử ở đúng ngưỡng mà ứng dụng dùng.
  - Đây là lý do D15 có các điều kiện về ảnh demo và về kết quả thùng.
- **Không làm:** không hạ ngưỡng tin cậy để "cứu" v7. Lý do giống D17: không có tập sạch để chọn ngưỡng.

## D20 — Phản ánh điểm rác từ màn quét gửi ảnh và vị trí cho đơn vị xử lý (17/12/2026)

- **Bối cảnh:** ngày 17/12 người dùng yêu cầu thêm chức năng sau khi quét rác bằng điện thoại: gửi phản ánh kèm ảnh và vị trí cho đơn vị dọn rác của Đà Nẵng hoặc của thành phố khác. Cùng ngày, người dùng yêu cầu đổi giao diện vì nền xanh đậm quá tối.
- **Quyết định:**
  - Sau khi có kết quả nhận diện, màn quét có nút "Báo điểm rác này". Ảnh và vị trí chỉ được gửi khi người dùng bấm "Gửi phản ánh".
    - Đây là ngoại lệ có chủ đích với D11 (tọa độ không rời trình duyệt khi phân loại). Phần phân loại vẫn giữ đúng D11.
  - Vị trí lấy theo thứ tự: EXIF của ảnh, vị trí hiện tại, hoặc chọn trên bản đồ.
    - Qua http (mạng LAN hoặc Tailscale), trình duyệt chặn định vị, nên ứng dụng mở bản đồ để chọn.
  - Ảnh được lưu dạng ảnh thu nhỏ JPEG đã bỏ EXIF và hiện công khai trên bản đồ phản ánh. Giao diện báo trước điều này cho người dùng.
  - Đơn vị nhận được chọn theo `cityAt` (`configs/city_regions.json`) và lưu vào cột mới `litter_reports.city_id`. Thành phố không nằm trong danh sách thì `city_id` là `NULL`.
  - Danh sách đơn vị nằm ở `backend/app/cleanup_units.json`, đọc qua `GET /api/litter-reports/units`:
    - Đà Nẵng: Tổng đài 1022 (gọi (0236) 1022, cổng 1022.vn, ứng dụng "1022 Đà Nẵng" và Zalo Tổng đài 1022). Nguồn: bài báo SGGP, tra ngày 17/12/2026. Trạng thái `needs_confirmation`.
    - Nagasaki và Yokkaichi: chưa tìm được kênh tiếp nhận công khai, trạng thái `channel_not_found`.
  - Hệ thống **không tự gửi** phản ánh tới thành phố vì chưa có API công khai. Sau khi gửi, ứng dụng hiện kênh chính thức và nội dung soạn sẵn để người dân tự chuyển tiếp.
  - Trang mới `#/xu-ly` ("Đơn vị xử lý") dành cho đơn vị xử lý: lọc theo thành phố và trạng thái, đổi trạng thái chưa xử lý → đang xử lý → đã xử lý qua `PATCH /api/litter-reports/{id}/status`.
- **Rủi ro đã biết:**
  - `PATCH` trạng thái chỉ được bảo vệ bằng mã truy cập chung (`WASTE_ACCESS_CODE`), chưa có tài khoản riêng cho đơn vị xử lý. Ai có mã đều đổi được trạng thái. Chấp nhận được cho demo; triển khai thật cần đăng nhập.
  - Kênh tiếp nhận cần được thành phố xác nhận trước khi giới thiệu là kênh chính thức.
- **Sửa lỗi kèm theo:** `backend/app/main.py` thiếu `import base64`, nên trước đây mọi ảnh phản ánh đều bị bỏ mà chỉ ghi cảnh báo vào log. Lỗi được phát hiện nhờ test `backend/tests/test_litter_report_units.py`.
- **Giao diện:**
  - Bảng màu sáng "Lá non" (nền #f4f8f2, màu chính #2f7d4f, màu biển #2a6f97), có biểu tượng lá, xe rác và sóng.
  - Chế độ tối không còn tự bật theo hệ điều hành; chỉ bật khi có `data-theme="dark"`.
  - Decision Engine và model không đổi.
