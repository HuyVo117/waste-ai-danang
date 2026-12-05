# Kiểm kê dataset rác thực tế có bounding box (giai đoạn 3)

Kiểm kê ngày 05/12/2026. Mọi giấy phép đều được đọc tại trang gốc ghi trong bảng (Zenodo đọc qua API `zenodo.org/api/records/<id>`). Bộ nào chưa xác minh được giấy phép thì **không tải**. Cột "Danh sách cấm" đối chiếu với mục "Nguồn không được dùng" trong `docs/OPENVOCAB_TEST_GUIDE.md`. Tập test của nhóm (`openvocab_test/test`, `vn_selfshot_test`) chỉ dùng ảnh nhóm tự chụp, nên không bộ nào dưới đây được đưa vào test.

## Bảng tổng hợp

| Dataset | Giấy phép (nguồn) | Ảnh | Lớp | Nhãn | Bối cảnh | Danh sách cấm | Trên máy | Dùng được cho 9 nhóm? |
|---|---|---:|---|---|---|---|---|---|
| **TACO** v1.0 | CC BY 4.0 ([Zenodo 3587843](https://zenodo.org/records/3587843)). Từng ảnh trong annotation ghi: 466 "ODBL (c) OpenLitterMap", 319 "CC", 715 để trống. Code trên GitHub là MIT. | 1.500 | 60 lớp, 28 lớp cha | mask + bbox (COCO) | rừng, đường, bãi biển | **Có**: là dữ liệu train của nhóm | annotation + ảnh (đã dùng train v3) | Có: giữ 4.105/4.784 box |
| **pLitterStreet** | CC BY 4.0 ([Zenodo 8288500](https://zenodo.org/records/8288500)) | 13.064 | 10: litter, pile, face mask, trash bin, plastic bag, bottle, cup, rope, sachet, straw | bbox (COCO) | camera gắn xe, chụp lề đường ở Thái Lan và Sri Lanka, cùng ảnh điện thoại vùng Mekong | Không | **chỉ annotation** (8,7 MB, MD5 khớp); chưa tải ảnh (13,7 GB) | Một phần: 17.933/79.101 box |
| **PlastOPol** v1.0 | CC BY 4.0 ([Zenodo 5829156](https://zenodo.org/records/5829156)) | 2.418 | 1 (`litter`) | bbox | ảnh của Marine Debris Tracker, nhiều môi trường | **Có**: nhóm đang dùng làm tập test chéo | có | Không: chỉ có một lớp chung |
| **UAVVaste** | CC BY 4.0 ([Zenodo 8214061](https://zenodo.org/records/8214061)). Code là Apache-2.0 ([GitHub](https://github.com/PUTvision/UAVVaste)). | 772 (3.718 vật) | chưa xác minh (rác chung) | bbox + mask (COCO) | ảnh drone bay thấp | Không | không | Không: góc chụp từ trên không, lớp chung |
| **BePLi** v1, v2 | **CC BY-NC-SA 4.0** ([SEANOE 10.17882/92297](https://doi.org/10.17882/92297), [v2](https://www.seanoe.org/data/00858/96963/)) | 3.709 / 3.722 | 1 ("plastic litter") | mask | bãi biển Yamagata, Nhật Bản | Không | không | Không: một lớp; giấy phép phi thương mại và chia sẻ tương tự |
| **ZeroWaste** | **CC BY-NC 4.0** ([trang dự án](http://ai.bu.edu/zerowaste/)) | 4.503 + 6.212 + 1.410 | chưa xác minh trên trang đã đọc | segmentation | dây chuyền phân loại công nghiệp | Không | không | Không: khác bối cảnh đường phố |
| **WaRP** (Kaggle) | CC0 theo khai báo của trang Kaggle (`parohod/warp-waste-recycling-plant-dataset`), chưa đối chiếu lại | (đã dùng) | lớp theo chai, lon, carton | bbox | dây chuyền nhà máy tái chế | **Có**: là dữ liệu train của nhóm | có | Đã ánh xạ trong `prepare_multisource_waste.py` |
| **MJU-Waste** | Code là MIT ([GitHub](https://github.com/realwecan/mju-waste)); **giấy phép dữ liệu không ghi** | – | – | COCO / VOC | – | – | không | **Không tải** (giấy phép chưa rõ) |
| **TrashBox** | **không ghi giấy phép** ([GitHub](https://github.com/nikhilvenkatkumsetty/TrashBox)) | 17.785 | 7 nhóm vật liệu | không ghi | – | – | không | **Không tải** |
| **Drinking Waste Classification** (Kaggle) | không đọc được trang ([Kaggle](https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification)) | – | – | – | – | – | không | **Không tải** (chưa xác minh) |
| **TrashCan 1.0** | trang trả về 403 | – | – | – | dưới nước | – | không | **Không tải**; bối cảnh cũng khác |
| **detect-waste** | Repo MIT; giấy phép của 9 bộ nguồn **không ghi** ([GitHub](https://github.com/wimlds-trojmiasto/detect-waste)) | – | gộp nhiều bộ | – | – | – | không | Không dùng bản gộp; nếu cần thì lấy từng bộ nguồn |

### Dataset rác có bbox chụp ở Việt Nam

- **Chưa tìm được bộ nào có giấy phép rõ ràng.**
- README của pLitter ([GitHub](https://github.com/gicait/pLitter)) ghi pLitterStreet có Cần Thơ (Việt Nam). Nhưng bản phát hành trên Zenodo chỉ có các thư mục Rangsit, Taladthai, Chiangrai, Ubon (Thái Lan), Hanwella, Mawanella (Sri Lanka) và `Mekong_2020`. `Mekong_2020` gồm 417 ảnh điện thoại, hầu như chỉ có nhãn `litter` và `pile`, đúng như README mô tả là "Other Mekong river basin areas (contains only piles)". **Không tách được phần ảnh Việt Nam.**
- "VN Trash classification" trên Kaggle là bộ **phân loại** (không có bbox) theo kết quả tìm kiếm, chưa xác minh.
- Vì vậy nguồn đánh giá cho Việt Nam là `data/vn_selfshot_test/` do nhóm tự chụp.

### Dữ liệu khác đang có trên máy

Các bộ này đều là dữ liệu của nhóm nên thuộc danh sách cấm cho tập đánh giá:

- HF street (khai báo MIT, chỉ dùng làm ảnh âm);
- Kaggle garbage;
- Roboflow medical waste;
- RecyBat24 (pin);
- MaskNet (MIT, khẩu trang ngoài phố);
- LVIS và Open Images (thuộc danh sách cấm vì là dữ liệu pretrain).

Xem thêm `docs/DATASET_AUDIT_TASK03A.md` và `docs/MULTISOURCE_BATTERY_RESULTS.md`.

## Ánh xạ sang 9 nhóm của detector

Lệnh: `scripts/map_external_labels.py`. File ánh xạ ở `configs/label_maps/<dataset>.yaml`.

- Mỗi lớp nguồn khai báo đúng một lần: ánh xạ sang một nhóm, hoặc bỏ kèm lý do. Lớp chưa khai báo thì lệnh dừng.
- Hai cách xử lý ảnh có vật bị bỏ:
  - **bỏ cả ảnh** (mặc định): vật không có box mà vẫn nằm trong ảnh sẽ dạy model rằng nó là nền;
  - **chỉ bỏ box**: giữ được nhiều ảnh hơn nhưng nhiễu hơn.

| | TACO | pLitterStreet |
|---|---:|---:|
| Box nguồn | 4.784 | 79.101 |
| Box ánh xạ được | 4.105 (86%) | 17.933 (23%) |
| Box bị bỏ | 679: Unlabeled litter 517, Broken glass 138, Aerosol 10, Food waste 8, Plastic gloves 4, Battery 2 | 61.168: litter 58.283, pile 1.295, face mask 822, trash bin 768 |
| Ảnh giữ được nếu **bỏ cả ảnh** | 1.205 / 1.500 | 1.405 / 13.064 (196 ảnh âm) |
| Ảnh giữ được nếu **chỉ bỏ box** | 1.472 | 7.870 |
| Box theo nhóm, nếu bỏ cả ảnh | bottle_jar 297, can 207, cup 135, carton 205, cap_lid 273, bag_film_wrapper 592, paper 97, cigarette 376, other_litter 618 | bottle_jar 246, cup 85, bag_film_wrapper 1.278, other_litter 199; các nhóm khác 0 |

**Lý do bỏ:**
- Pin, bình xịt, kính vỡ, khẩu trang và găng tay là vật nguy hại hoặc có thể là rác y tế. Gộp chúng vào `other_litter` sẽ chỉ chúng vào thùng thường.
- Rác hữu cơ thuộc thùng khác.
- Các lớp chung "litter" hoặc "Unlabeled litter" có thể là chai hay túi, nên không gán vào một nhóm cụ thể được.
- "pile" (đống rác) và "trash bin" (thùng rác) không phải là một vật rác.

**Nhận xét cho việc train sau này (chưa train):**
- TACO đã nằm trong dữ liệu train hiện tại. Script mới chỉ làm việc ánh xạ chặt hơn: trước đây mọi lớp lạ đều bị dồn vào `other_litter`.
- pLitterStreet đóng góp chủ yếu túi, màng và vỏ gói chụp ở lề đường Đông Nam Á, gần bối cảnh Đà Nẵng. Nhưng phần dùng được nhỏ (1.405 ảnh nếu bỏ cả ảnh), và **55% số box nhỏ hơn 32×32 px**, vì ảnh chụp từ xe chạy với độ phân giải 1920×1080.
- Muốn dùng pLitterStreet thì phải tải 13,7 GB ảnh. Việc này chỉ làm sau khi người dùng duyệt train lại.
