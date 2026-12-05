# Hướng dẫn gán nhãn tập đánh giá nhánh nhận diện mở rộng (`openvocab_test`)

Tập này đo nhánh Grounding DINO (ADR D9, D10). Kết quả đo dùng cho ba việc:

- chọn ngưỡng riêng cho từng lớp;
- quyết định có bật lớp mồi (negative prompt) hay không;
- quyết định có làm giai đoạn 4 (chưng cất sang YOLO) hay không.

Hai quy tắc không có ngoại lệ:

- **Chỉ gán bằng tay.** Không dùng tính năng tự gán nhãn, SAM, model gợi ý, và không lấy kết quả của Grounding DINO hay YOLO làm điểm bắt đầu. Nếu làm vậy thì ta đang chấm model bằng chính câu trả lời của nó.
- **Không bao giờ dùng tập này để train** hay để sinh nhãn giả, kể cả ở giai đoạn 4.

## Cấu trúc thư mục

Lệnh `init` đã tạo sẵn cấu trúc này. Thư mục nằm trong `data/` nên không bao giờ lên Git.

```
data/openvocab_test/
  classes.txt          thứ tự lớp: dòng 1 là id 0
  dev/images/          ảnh dùng để chọn ngưỡng
  dev/labels/
  test/images/         ảnh dùng để báo cáo, không dùng để chọn gì cả
  test/labels/
```

Quy ước nhãn:

- Nhãn theo định dạng YOLO. Mỗi ảnh có một file `.txt` **cùng tên** với ảnh.
- Mỗi dòng có dạng `id cx cy w h`, các số đã chuẩn hóa về khoảng 0–1.
- Ảnh không có vật nào thuộc 18 lớp vẫn phải có **file `.txt` rỗng**. Thiếu file nhãn thì lệnh `check` báo lỗi. Vì vậy "quên gán" và "ảnh không có vật" không bao giờ bị lẫn với nhau.

## Chia dev và test theo session

- Một **session** là một buổi chụp ở một địa điểm, ví dụ "06/12 Hòa Khánh". Mỗi lần chạy `prepare` là một session (`--session`), và tên session được ghi vào manifest.
- Chia dev và test **theo session, không chia ngẫu nhiên từng ảnh.** Cả một session vào dev, hoặc cả một session vào test. Các ảnh chụp cùng một đống rác giống nhau rất nhiều; nếu chia lẻ từng ảnh thì test bị lộ từ dev và số liệu sẽ đẹp hơn thực tế.
- `check` và `lock` báo lỗi nếu một session có ảnh ở cả `dev/` lẫn `test/`, hoặc nếu một ảnh bị kéo sang thư mục khác bằng tay.
- Chọn trước session nào vào dev, session nào vào test, **trước khi** xem model chạy ra sao trên các ảnh đó. Tỉ lệ khoảng 1/3 số session cho dev, 2/3 cho test.
- Cùng một địa điểm mà chụp ở hai ngày khác nhau thì nên cho vào cùng một phần, vì đồ vật ở đó thường vẫn còn.

## Quy tắc khi chụp

- **Mỗi vật xuất hiện trong tối đa 3 ảnh.** Một cái tủ hay một tấm nệm cụ thể chỉ được nằm trong tối đa 3 ảnh của cả tập, tính cả các ảnh chụp khác góc. Nếu đã chụp nhiều hơn, chỉ giữ 3 ảnh khác nhau nhất (góc, khoảng cách, ánh sáng). Lý do: một vật xuất hiện trong nhiều ảnh sẽ chiếm phần lớn số liệu của lớp đó. Script không kiểm được quy tắc này, nên người kiểm (người B) rà lại.
- Mọi ảnh có cùng một vật phải nằm trong cùng một session. Điều này tự đúng nếu mỗi buổi chụp là một session.
- **Tránh mặt người và biển số xe.**
  - Khi chụp, chờ người đi qua và chọn góc không có xe.
  - Nếu không tránh được thì cắt bỏ hoặc làm mờ vùng đó **trước khi** chạy `prepare`.
  - Ảnh vẫn còn mặt người nhìn rõ hoặc biển số đọc được thì không đưa vào tập.
- Không chụp vào trong nhà, sân hay cửa sổ nhà người khác. Chỉ chụp vật đã để ra nơi công cộng.

## Cần bao nhiêu ảnh

| | dev | test |
|---|---:|---:|
| Mỗi lớp cồng kềnh (chăn nệm, nội thất, xe đạp, vali) | ≥ 10 vật | ≥ 30 vật |
| Mỗi lớp khác muốn có số liệu | ≥ 10 vật | ≥ 10 vật |
| Ảnh âm (không có vật nào trong 18 lớp) | ≥ 15 ảnh | ≥ 30 ảnh |

- Lớp có dưới 10 vật bị script ghi "thiếu dữ liệu" thay vì kết luận đạt hay chưa đạt.
- Kể cả có 30 box dự đoán, khoảng tin cậy 95% của precision vẫn rộng: precision 0,80 tương ứng khoảng 0,62–0,90. Muốn kết luận chắc hơn thì cần nhiều ảnh hơn.

Ảnh âm là chỗ nhánh mở rộng hay báo nhầm, và cũng là chỗ để đo tác dụng của lớp mồi. Nên chụp:

- phên hoặc lưới gỗ;
- cột đá, cột bê tông;
- gạch lát nền, tường, hàng rào;
- lề đường chỉ có rác nhỏ (chai, túi: phần đó là việc của YOLO);
- cảnh phố không có đồ cồng kềnh.

## Nguồn ảnh

- **Tập test chỉ gồm ảnh nhóm tự chụp.** Mục "Nguồn không được dùng" bên dưới giải thích vì sao ảnh trên mạng không thể dùng cho test.
- Nên chụp ở Đà Nẵng: điểm tập kết rác, lề đường, hẻm, chân công trình. Chụp bằng điện thoại bình thường, đổi góc, khoảng cách và ánh sáng.
- Ảnh trên mạng hoặc từ dataset ngoài chỉ dùng cho **dev**, phải có giấy phép rõ ràng (CC0, CC BY…), và đưa vào bằng `import-external`. Lệnh này ghi link và giấy phép vào manifest.
- **Không đưa vào tập:**
  - ảnh đồ cồng kềnh gửi qua web ngày 04/12/2026 (ảnh này đã dùng để chọn lớp mồi);
  - ảnh trong `demo_set/`;
  - ảnh đã dùng để train, và mọi ảnh trong `data/raw/`, `data/processed/`;
  - các nguồn trong mục "Nguồn không được dùng";
  - ảnh có mặt người rõ hoặc biển số xe đọc được (xem "Quy tắc khi chụp").

## Đưa ảnh vào

```bash
backend/.venv-linux/bin/python eval/run_openvocab_eval.py prepare --src <thư mục ảnh của một buổi> --split test --session "06/12 Hoa Khanh"
```

Lệnh này làm các việc sau:

- xoay ảnh theo EXIF;
- xóa toàn bộ metadata, kể cả GPS;
- đặt tên ảnh theo hash;
- bỏ ảnh trùng.

Luôn đưa ảnh vào bằng lệnh này **trước khi** gán nhãn. Nếu gán nhãn trên ảnh chưa xoay, box sẽ lệch so với ảnh mà model nhìn thấy.

## Ảnh từ dataset ngoài (chỉ cho dev)

```bash
backend/.venv-linux/bin/python eval/run_openvocab_eval.py import-external --src <thư mục ảnh> \
    --license "CC BY 4.0" --source-url https://... [--dataset "<tên>"] [--session "<tên>"]
```

- Lệnh này chỉ đưa ảnh vào `dev/`, không có tùy chọn để đưa vào `test/`. Nếu kéo ảnh sang `test/` bằng tay thì `check` báo lỗi.
- Bắt buộc có `--license` và `--source-url`. Thiếu một trong hai, hoặc giấy phép ghi "unknown", thì lệnh từ chối.
- Lệnh chỉ chép ảnh, không đọc nhãn gốc của dataset. Nhóm gán nhãn lại theo hướng dẫn này. Lệnh có báo số file nhãn gốc đã bỏ qua.
- Nguồn và giấy phép được ghi vào `manifest.json` và vào mục "Nguồn ảnh" của `docs/eval_openvocab.md`.
- Dataset nằm trong dữ liệu pretrain của Grounding DINO thì bị từ chối (xem mục "Nguồn không được dùng" bên dưới).

## Nguồn không được dùng cho tập đánh giá (rò rỉ dữ liệu)

Nếu ảnh trong tập đánh giá đã có trong dữ liệu model được huấn luyện, thì ta đang đo trí nhớ của model chứ không đo khả năng nhận diện ảnh mới.

**Model đang dùng.** Artifact `IDEA-Research/grounding-dino-tiny` được chuyển từ checkpoint gốc `groundingdino_swint_ogc.pth`. Script chuyển đổi của transformers ghi: `"grounding-dino-tiny": "https://huggingface.co/ShilongLiu/GroundingDino/resolve/main/groundingdino_swint_ogc.pth"` [HF]. Bảng model của repo gốc ghi dòng `GroundingDINO-T | Swin-T | O365,GoldG,Cap4M` [REPO]. Bảng 2 của paper ghi "Grounding DINO T (Ours) Swin-T O365,GoldG,Cap4M" [GD].

| Nguồn | Vì sao không dùng | Trích dẫn |
|---|---|---|
| **Objects365 (O365)** | Pretrain trực tiếp: "we pre-train the Grounding DINO T on O365v1" (khoảng 600 nghìn ảnh). | [GD] Phụ lục B |
| **Flickr30k, Flickr30k Entities** | Thuộc GoldG: "GoldG contains images in Flickr30k entities [37, 38] and Visual Genome [20]." | [GD] Phụ lục B |
| **Visual Genome, GQA** | Thuộc GoldG (dòng trên). GLIP mô tả GoldG là "0.8M human-annotated gold grounding data curated by MDETR [23], including Flickr30K, VG Caption [28], and GQA [19]". | [GD], [GLIP] mục 4 |
| **MS COCO, RefCOCO/+/g, LVIS** | Toàn bộ ảnh Visual Genome là ảnh COCO: "uses 108,249 images from the intersection of the YFCC100M (Thomee et al., 2016) and MS-COCO" [VG]. GLIP ghi "We have removed COCO images from the dataset" nhưng không nói rõ đã bỏ những ảnh nào, nên không loại trừ được. Bản Grounding DINO L dùng thẳng COCO và RefC: "O365,OI,GoldG,Cap4M,COCO,RefC" [GD]. YOLO của nhóm khởi tạo từ `yolo26n.pt`, là trọng số Ultralytics huấn luyện trên COCO, nên phép so sánh ở giai đoạn 4 sẽ không công bằng. LVIS gán nhãn trên ảnh COCO: "We plan to annotate the 164k images in COCO 2017" [LVIS]. | [VG], [GLIP], [GD], [LVIS] |
| **Open Images** | Pretrain của bản L: "We use COCO [29], O365 [43], and OpenImage(OI) [19] for our model pretrain." Bản B trên repo cũng có "OpenImage" [REPO]. Nhóm còn đã dùng Open Images cho `test_hazard_v1`. | [GD] Phụ lục B, [REPO] |
| **ImageNet** | Backbone được pretrain trên ImageNet-1K: cấu hình gốc ghi `backbone = "swin_T_224_1k"`. | [REPO] config |
| **Ảnh web nói chung** (chỉ áp dụng cho test) | Cap4M là "4M image-text pairs collected from the web with boxes generated by GLIP-T (C)". Danh sách ảnh không được công bố, nên không loại trừ được bất kỳ ảnh web nào. Vì vậy test chỉ dùng ảnh tự chụp. Dev vẫn được dùng ảnh web có giấy phép: nếu có rò rỉ thì chỉ ảnh hưởng tới việc chọn ngưỡng. | [GLIP] mục 4 |
| **ODinW** (nếu sau này đổi sang bản Swin-B) | Bản B dùng "ODinW-35" [REPO]. GLIP mô tả ODinW: "We choose 13 public datasets on Roboflow". Bản T mà ta đang dùng không có ODinW. | [REPO], [GLIP] |
| **Dữ liệu của chính nhóm** | Mọi ảnh trong `data/raw/` và `data/processed/` (TACO, WaRP, Kaggle garbage, Roboflow, RecyBat24, MaskNet, PlastOPol, LVIS, Open Images…), và cả `demo_set/`. Các ảnh này đã dùng để train hoặc test detector; giai đoạn 4 sẽ so YOLO với Grounding DINO trên tập này. | `data/raw/` |

`import-external` từ chối khi link hoặc tên dataset khớp Objects365, Flickr30k, Visual Genome, GQA, COCO, RefCOCO, LVIS, Open Images hoặc ImageNet. Ảnh web lẻ và dữ liệu của nhóm thì lệnh không tự nhận ra được, nên người nhập phải tự kiểm tra.

Tài liệu dẫn (các câu trích ở trên được đối chiếu trực tiếp với bản PDF hoặc mã nguồn ngày 05/12/2026):

- **[GD]** Liu, S. et al. (2023). *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection.* arXiv:2303.05499v5. Bảng 2 và Phụ lục B "Data Usage". <https://arxiv.org/abs/2303.05499>
- **[GLIP]** Li, L. H. et al. (2021). *Grounded Language-Image Pre-training.* arXiv:2112.03857. Mục 4, mô tả GLIP-T (C), GLIP-T và ODinW. <https://arxiv.org/abs/2112.03857>
- **[VG]** Krishna, R. et al. (2016). *Visual Genome: Connecting Language and Vision Using Crowdsourced Dense Image Annotations.* arXiv:1602.07332. Phần mở đầu. <https://arxiv.org/abs/1602.07332>
- **[LVIS]** Gupta, A., Dollár, P., Girshick, R. (2019). *LVIS: A Dataset for Large Vocabulary Instance Segmentation.* arXiv:1908.03195. Chú thích 1. <https://arxiv.org/abs/1908.03195>
- **[REPO]** IDEA-Research/GroundingDINO: bảng model trong README và `groundingdino/config/GroundingDINO_SwinT_OGC.py`. <https://github.com/IDEA-Research/GroundingDINO>
- **[HF]** huggingface/transformers: `src/transformers/models/grounding_dino/convert_grounding_dino_to_hf.py`. <https://github.com/huggingface/transformers>

## 18 lớp

Thứ tự id phải đúng như `classes.txt`.

| id | Lớp | Gồm | Không gán vào lớp này |
|---:|---|---|---|
| 0 | `bedding` | nệm, futon, chăn, gối, đệm ghế rời | sofa (lớp 1) |
| 1 | `furniture` | bàn, ghế, tủ, kệ, ngăn kéo, sofa, bàn làm việc; gãy hoặc tháo rời một phần mà vẫn nhận ra | phên hoặc lưới gỗ, ván rời, cửa, khung cửa, pallet |
| 2 | `bicycle` | xe đạp, kể cả xe hỏng hoặc thiếu bánh | xe máy |
| 3 | `suitcase` | vali, vali kéo | ba lô, túi xách |
| 4 | `umbrella` | ô, dù mọi cỡ | |
| 5 | `small_appliance` | quạt điện, nồi cơm điện, máy hút bụi, ấm siêu tốc, máy sấy tóc, máy sưởi | |
| 6 | `microwave` | lò vi sóng | |
| 7 | `big_appliance` | TV, tủ lạnh, máy giặt, điều hòa (cục nóng hoặc cục lạnh) | |
| 8 | `computer` | laptop, thùng máy tính, màn hình máy tính | |
| 9 | `phone` | điện thoại di động | |
| 10 | `spray_can` | bình xịt kim loại (thuốc côn trùng, sơn, keo xịt tóc…) | chai nhựa có vòi bóp tay |
| 11 | `fluorescent` | bóng đèn tuýp huỳnh quang, bóng đèn tròn hoặc compact | |
| 12 | `bucket` | xô nhựa hoặc kim loại | thùng rác, chậu |
| 13 | `cookware` | nồi, chảo | nồi cơm điện (lớp 5) |
| 14 | `ceramics` | bát, đĩa, cốc sứ | cốc nhựa, cốc giấy (việc của YOLO) |
| 15 | `clothes` | quần áo, áo khoác | giày dép, túi |
| 16 | `stuffed_toy` | thú bông, gấu bông | |
| 17 | `tire` | lốp xe rời (xe máy, ô tô, xe đạp) | lốp đang gắn trên xe đạp (chỉ gán xe đạp) |

## Quy tắc vẽ box

1. Gán **mọi** vật thuộc 18 lớp mà người xem ảnh ở cỡ bình thường nhận ra được. Bỏ sót một vật thì model bị tính sai oan.
2. Box ôm sát phần nhìn thấy được. Vật bị che một phần thì chỉ box phần nhìn thấy, không đoán phần bị che.
3. Mỗi vật một box. Một chồng vật cùng loại (ví dụ chồng ghế):
   - tách được từng cái thì mỗi cái một box;
   - không tách được thì không dùng ảnh đó.
4. Gặp vật không chắc là gì (quá nhỏ, quá mờ, hoặc không biết là nệm hay tấm xốp) thì **không dùng ảnh đó** thay vì đoán. Ghi tên ảnh và lý do vào `data/openvocab_test/excluded.csv`.
5. Rác thuộc 9 nhóm của YOLO (chai, lon, cốc, túi, giấy…) **không gán** trong tập này.
6. Vật ngoài 18 lớp (xe máy, cửa, pallet, xốp…) **không gán**. Ảnh chỉ có những thứ đó là ảnh âm.

## Phân công ba người

- Người A gán nhãn.
- Người B kiểm từng ảnh: box thiếu, box thừa, sai lớp, một vật xuất hiện quá 3 ảnh, còn mặt người hoặc biển số. A sửa xong thì ảnh mới được tính là xong.
- Người C rà ngẫu nhiên khoảng 10% số ảnh.
- Ghi người gán và người kiểm của từng ảnh vào `data/openvocab_test/review_log.csv`.

## Công cụ gán (xuất định dạng YOLO)

**makesense.ai** chạy trong trình duyệt, không cần cài:

1. Chọn Object Detection rồi nạp ảnh.
2. Tạo nhãn bằng cách nạp `classes.txt` để giữ đúng thứ tự.
3. Vẽ box.
4. Vào Actions, chọn Export Annotations, chọn định dạng YOLO.

**Không bật** chế độ AI gợi ý box của công cụ này.

**Label Studio** cài trên máy, cả nhóm dùng được qua mạng LAN:

1. Cài bằng `pip install label-studio` trong một venv riêng, **không** cài vào `backend/.venv-linux`.
2. Chọn mẫu "Object Detection with Bounding Boxes". Tên nhãn đúng như trong `classes.txt`.
3. Xuất bằng Export, chọn YOLO.

**Không bật** ML backend hay pre-annotation.

Sau khi xuất:

- Chép các file `.txt` vào `<split>/labels/`.
- Kiểm tra thứ tự lớp trong file `classes.txt` mà công cụ xuất ra phải **trùng** với `data/openvocab_test/classes.txt`. Khác thứ tự là sai lớp toàn bộ.
- Tạo file `.txt` rỗng cho các ảnh âm, nếu công cụ không tự xuất.

## Kiểm tra, khóa và chạy

```bash
backend/.venv-linux/bin/python eval/run_openvocab_eval.py check
backend/.venv-linux/bin/python eval/run_openvocab_eval.py lock --name openvocab_test_v1
backend/.venv-linux/bin/python eval/run_openvocab_eval.py run --lock eval/locks/openvocab_test_v1.lock
```

- `check` báo lỗi định dạng, ảnh thiếu nhãn, ảnh còn cờ xoay EXIF, và đếm số vật theo lớp.
- `lock` đóng băng tập. Sau khi khóa, không sửa ảnh hay nhãn nữa. Cần sửa thì khóa một phiên bản mới (`openvocab_test_v2`) và ghi lý do.
- `run` mất khoảng 0,5 s mỗi ảnh cho mỗi prompt trên GPU. Kết quả model được lưu đệm, nên chạy lại không phải suy luận lại.

Kết quả ghi vào `docs/eval_openvocab.md` và `eval/scorecards/openvocab_<thời gian>.json`. Cấu hình demo **không đổi** cho tới khi số liệu được duyệt.
