# Bắt đầu làm việc với dự án (cho người mới clone)

Dự án: AI phân loại rác cho Đà Nẵng, gồm detector YOLO 9 nhóm rác, tầng quyết định thùng, luật theo thành phố (Đà Nẵng, Nagasaki, Yokkaichi), nhánh tìm đồ cồng kềnh (Grounding DINO) và web demo có ghép đôi điện thoại. Mốc: đóng băng model 18/12, đóng băng tính năng 19/12, bảo vệ khoảng 26/12/2026.

## 1. Clone và cài đặt

Đã kiểm trên Ubuntu với Python 3.14 và Node 24. Có GPU NVIDIA thì nhanh hơn, nhưng không bắt buộc.

```bash
git clone https://github.com/HuyVo117/waste-ai-danang.git
cd waste-ai-danang
python3.14 -m venv backend/.venv-linux
# có GPU NVIDIA (CUDA 12.6); không có GPU thì bỏ --index-url để cài bản CPU
backend/.venv-linux/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
backend/.venv-linux/bin/python -m pip install -r backend/requirements.txt -r backend/requirements-safety.txt -r backend/requirements-dev.txt -r backend/requirements-openvocab.txt
npm --prefix frontend ci --no-audit --no-fund
```

Kiểm tra cài đặt (chưa cần model):

```bash
backend/.venv-linux/bin/python -m pytest -q        # khoảng 367 test qua; ~27 test bỏ qua vì thiếu model
npm --prefix frontend test && npm --prefix frontend run lint && npm --prefix frontend run build
```

## 2. Những thứ KHÔNG có trong Git

Repo là public. Vì vậy weights, dữ liệu và database không bao giờ được đưa lên Git. Muốn chạy được model thì xin chủ dự án (Huy) gói artifact riêng tư rồi giải nén vào gốc repo:

| Thư mục | Nội dung | Dung lượng | Cần cho |
|---|---|---:|---|
| `runs/waste_pilot/yolo26n_v4_960/` | detector đang dùng từ 16/12 (`weights/best.pt`, 960 px; ADR D16). Bản cũ v1.0: `runs/waste_pilot/yolo26n_multisource30_v1/` | 5 MB | phân tích ảnh |
| `runs/battery_screen/yolo26n_cls_multisource_v2/` | classifier pin v2 | 3 MB | cảnh báo pin |
| `models/registry/` | bản chuẩn của hai model trên, kèm `sha256.txt` | 8 MB | đánh giá (`eval/run_eval.py`) |
| `data/teacher_student/teacher_artifacts/grounding_dino_tiny/` | Grounding DINO tiny | 659 MB | gợi ý đồ cồng kềnh, Teacher |
| `data/processed/waste_multisource_v3/` | dữ liệu train/val/test | 222 MB (bản đã bỏ ảnh thiếu giấy phép) | train, chạy lại baseline |

- Backend kiểm hash trước khi nạp model. File sai hash thì backend báo "chưa sẵn sàng" chứ không chạy.
- Thiếu Grounding DINO thì nhánh đồ cồng kềnh tự tắt (`WASTE_OPEN_VOCAB=0`), phần còn lại vẫn chạy.

## 3. Chạy demo

```bash
scripts/run_demo.sh        # build giao diện, chạy app và API ở cổng 8000
```

- Mở `http://localhost:8000`. Điện thoại quét mã QR ở trang **Màn hình lớn**.
- Kịch bản demo: `docs/DEMO_CHECKLIST.md`.
- Xem dữ liệu hệ thống đang lưu: `backend/.venv-linux/bin/python scripts/show_db.py`.

### Sau mỗi lần train

- Đo trên các tập đã khóa: `backend/.venv-linux/bin/python eval/run_eval.py run --model <best.pt> --imgsz <640|960> --lock eval/locks/smoke_v3_val.lock eval/locks/plitter_test_v1.lock`.
- Thêm một dòng ghi chú vào `NOTES` trong `scripts/training_log.py`, rồi chạy script đó để cập nhật `docs/TRAINING_LOG.md` và `eval/training_runs.csv`. Báo cáo lấy số từ đây.

### Gắn nhãn tay (trang `#/label`)

```bash
backend/.venv-linux/bin/python scripts/train_pool.py init        # tạo data/train_pool (9 lớp)
backend/.venv-linux/bin/python scripts/train_pool.py prepare --src <thư mục ảnh> --session "<ngày, ai chụp, ở đâu>"
```

- Mở `http://localhost:8000/#/label`, nhập tên, chọn tập, kéo chuột khoanh từng vật, chọn nhãn rồi bấm Lưu. Nhãn được lưu dạng YOLO vào `labels/`, nhật ký người gắn ghi trong `label_log.jsonl`.
- Phím tắt: 1–9 chọn nhãn, Delete xóa box, Enter lưu rồi sang ảnh tiếp theo.
- Trang tự nhận mọi thư mục `data/*/classes.txt`. Ở đây gắn được cả `vn_selfshot_test` vì trang không hiện gợi ý của model. Ảnh đã khóa trong `eval/locks` thì chỉ xem được.
- Không đưa ảnh dùng để demo vào `train_pool`. Chỉ train lại từ các nhãn này khi đã được duyệt.

## 4. Đọc trước khi sửa

1. `AGENTS.md` và `docs/handover/AGENT_RULES.md`: quy tắc làm việc.
2. `docs/DECISIONS.md`: các quyết định kiến trúc D1–D13, đọc từ D8 trở đi để biết phần mới.
3. `docs/API_CONTRACT.md` và `docs/LOCAL_SETUP.md`.
4. `docs/HUONG_PHAT_TRIEN.md` và `docs/handover/CODEX_TASKS_2026-12-10.md`: việc còn mở.

## 5. Quy tắc bắt buộc

- Làm trên **nhánh riêng** rồi mở Pull Request vào `main`. Không push thẳng lên `main`.
- Mỗi thay đổi phải chạy đủ test (mục 1) trước khi commit.
- **Không commit** `.env`, khóa API, weights (`*.pt`), thư mục `data/` hay `models/`. `.gitignore` đã chặn các thứ này, đừng ép commit.
- **Tập test chỉ do người gán nhãn tay**, không dùng AI hay model để gợi ý. Các tập test là `data/vn_selfshot_test`, `data/openvocab_test` (cả dev lẫn test), PlastOPol test và `test_hazard_v1`. Tập test không bao giờ dùng để train; `scripts/train_yolo_pilot.py` tự từ chối nếu gặp ảnh của tập test.
- Không train lại khi chưa thống nhất với nhóm. Model mới chỉ thay model demo khi tốt hơn trên `vn_selfshot_test` mà không tụt trên test gốc (`eval/vn_selfshot.py baseline`).
- Chữ hiển thị cho người dùng bằng tiếng Việt; tên biến, hàm, file bằng tiếng Anh.

## 6. Việc đang cần làm (tính đến 11/12/2026)

- **Chụp và gán nhãn tay `vn_selfshot_test`**: ảnh rác ở Việt Nam, hướng dẫn trong `docs/VN_SELFSHOT_GUIDE.md`. Đây là việc gấp nhất để có số liệu domain shift trước 18/12.
- **Gán nhãn tay `openvocab_test`** để đánh giá nhánh Grounding DINO: `docs/OPENVOCAB_TEST_GUIDE.md`.
- **Đưa hàng đợi góp ý của người dùng vào workspace review** (ứng viên train): xem việc 2 trong `docs/handover/CODEX_TASKS_2026-12-10.md`.
- Việc nào không xong trước 17/12 thì ghi vào `docs/HUONG_PHAT_TRIEN.md`.
