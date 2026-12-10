# RDD-Extended — bàn giao chuẩn bị offline

**Trạng thái: CODE_READY / DATA_REVIEW_REQUIRED. Chưa huấn luyện mô hình mới.**

Mục tiêu: giảm nhầm vết vá thành vết nứt, vũng nước thường thành ổ gà; tăng Recall ổ gà chứa nước. Giữ 4 lớp YOLO26s. Không bắt buộc LE-FPR. Tối đa một module ECA-inspired P3 (3 tham số, kernel 3, gate 2×sigmoid, khởi tạo đồng nhất). Chỉ giữ ECA nếu Validation chứng minh lợi ích.

## 1. Đã thực hiện bằng dữ liệu thật, 0 token server

- Đọc ZIP V2 gốc và kiểm tra SHA A0: `cef0eaf81e7ad304a4340bebfc1407adb5711d10454f3621342cb3e81b57783a`.
- Lập kế hoạch 38.385 RDD2022, 7.903 SVRDD, 625 WaterFilled. RDD Train 26.870; Selection 4.571 (Fit+Selection hậu xử lý cũ), Calibration 1.186, Test 5.758. SVRDD theo khu vực: Train 3.947 Chaoyang/Fengtai, Selection 1.978 Haidian, Calibration 988 Dongcheng, Test 990 Xicheng. WaterFilled theo nhóm số ảnh 25 và liên kết pHash: 343/87/100/95. Đây là cách nhóm bảo thủ theo tên ảnh, không phải thông tin tuyến/quay được xác minh.
- Kiểm tra toàn bộ box manifest, không phát hiện cặp SHA/pHash bán kính Hamming ≤4 giữa các vai trò theo hash lịch sử. Phương pháp không chứng minh vắng mọi trùng lặp không gian/thời gian. Kiểm tra lại ảnh thật và hash thống nhất khi chuẩn bị.
- 416 ảnh SVRDD Train, 579 dự đoán nghi nhầm vết vá: confidence ≥0,25, IoA với vết vá ≥0,5, IoU với mọi hư hỏng mục tiêu <0,1. Cache A0_SVRDD kiểm SHA toàn member; chỉ giải mã dòng Train, không mở dự đoán Test. Đây là mẫu khó dựa trên nhãn yếu, không phải FP đã kiểm chứng thủ công.
- `SELFTEST.log`: PASS kiểm thử pHash, manifest, A0, chấm TP/FP, IoA vũng nước/vết vá, Recall wet, mẫu lặp, ECA forward/backward trên CPU, mock P3. Chưa có Ultralytics 8.4.212, ảnh gốc hoặc màn hình GUI trong môi trường offline; chưa kiểm thử YOLO thực, GUI thực, resume thực hoặc tốc độ GPU. Network container lỗi DNS khi tải Mendeley/PyPI.

## 2. Việc còn thiếu trước khi bật server

WaterFilled cũ chỉ có nhãn D40, wet_tags đều unknown. Không tự coi nó là 625 ảnh ổ gà chứa nước. Bộ dữ liệu vũng nước thường mới chưa được tải. `audit_inputs.py` hiện trả BLOCKED (exit 2). Cần người kiểm duyệt dữ liệu thật; không được tạo nhãn âm bằng cách xóa nhãn hư hỏng. `SOURCE_CATALOG.md` ghi nguồn và giấy phép ứng viên. Các ảnh gốc cũ vẫn được tham chiếu từ vault, không nằm trong ZIP này.

Trên Windows giải nén, chạy `SETUP_LOCAL.bat` (Python 3.11, không cần torch hay GPU). Mở PowerShell tại thư mục RDD_EXTENDED_READY. Dùng `.\.venv\Scripts\python.exe`.

### 2a. WaterFilled

Tải bộ gốc trên máy cá nhân tại https://data.mendeley.com/datasets/tp95cdvgm8/1 ; chọn Potholes.zip nếu trang cho phép, giải nén. Chạy:

```powershell
.\.venv\Scripts\python.exe code\review_gui.py water --images "D:\WaterFilled\IMG"
```

Công cụ đọc `plan/water_review.csv`, đối chiếu SHA ảnh với manifest (không khớp thì dừng từng ảnh). Nhãn box ban đầu là 3. Chọn box bằng chuột phải; chọn lớp 8 nếu có bằng chứng là ổ gà chứa nước, bấm Đổi lớp box chọn. Lớp 3 dùng cho ổ gà khô/không rõ. Kéo chuột trái thêm box hư hỏng thật còn thiếu, lớp 7 nếu vùng nước thường đã xác minh không phải ổ gà. Không chắc thì loại ảnh, không dùng nước làm tiêu chí duy nhất. Bấm DUYỆT chỉ sau khi xác minh tất cả nhãn mục tiêu. CSV tự lưu, không thay đổi vai trò dữ liệu. Có thể dùng CSV trực tiếp nếu muốn: approved=YES, reviewed_boxes_json đầy đủ các box pixel [class,x1,y1,x2,y2]. Không ghi YES hàng loạt.

### 2b. Vũng nước thường

Nguồn ứng viên ưu tiên: https://universe.roboflow.com/pothole-ucste/water-pothole-detection-0k8fi (2.539 ảnh hiển thị, chưa xác minh); nguồn học thuật RTK 701 ảnh segmentation: https://data.mendeley.com/datasets/hssswvmjwf/1. Nếu nguồn yêu cầu tài khoản, tải bằng trình duyệt máy cá nhân; không nhập API key vào script. Có thể dùng ảnh tự chụp được phép sử dụng. Giữ nguồn/giấy phép/nhóm quay. Dùng ảnh gốc, không dùng bản augment đã sinh ở export. Không chia ngẫu nhiên các frame cùng chuyến quay: nhóm theo tuyến/chuyến/nguồn ảnh thật, và giữ nhóm chỉ ở một vai trò. Nếu không biết nhóm, chọn cả nguồn vào một vai trò hoặc dùng nguồn mới khác để đánh giá.

Ví dụ nhập một nhóm đã xác minh của bộ YOLO (sửa đường dẫn, source, group, role cho đúng, không coi ví dụ là nhóm thực đã biết):

```powershell
.\.venv\Scripts\python.exe code\stage_yolo.py --images "D:\NewWater\group1\images" --labels "D:\NewWater\group1\labels" --data-yaml "D:\NewWater\data.yaml" --map auto --source WaterSourceA --license "CC BY 4.0" --group capture_001 --role train
.\.venv\Scripts\python.exe code\review_gui.py extra
```

`--map auto` chỉ tạo nhãn **tạm**, không duyệt. `crack` chung và lớp không rõ bị bỏ khỏi nhãn tạm; phải gán bổ sung đúng D00/D10/D20 hoặc loại ảnh. Không tự gán `puddle` là âm thật: GUI phải xác nhận. Nếu muốn tự đặt mapping, ví dụ `--map '{"0":3,"1":7}'` chỉ khi đã kiểm tra tên lớp trong YAML (Windows quoting có thể khác; dùng auto dễ hơn). Với ảnh không có label, dùng `stage_raw.py --images ... --source ... --license ... --group ... --role ...` rồi review; nhãn trống lúc nhập chưa được chấp nhận làm âm. Không dùng ảnh augment; không dùng ảnh không chắc độ sâu/biên ổ gà. Các ảnh nhập được copy vào inputs/extra_images, nhãn vào inputs/extra_labels, CSV lưu nhóm/vai trò.

Schema dùng cho review: 0 D00, 1 D10, 2 D20, 3 D40 khô/không rõ, 4 nắp cống, 5 vá dọc, 6 vá ngang, 7 vũng nước thật sự không phải ổ gà, 8 ổ gà chứa nước. Khi train, giữ 0–3, chuyển 8→3, loại 4–7 khỏi nhãn mục tiêu nhưng giữ các ảnh và các hư hỏng thật khác trong ảnh. Metadata 4–8 được giữ để chấm đúng bài toán.

### 2c. Kiểm tra readiness ngay trên Windows

```powershell
.\.venv\Scripts\python.exe code\audit_inputs.py
```

Chỉ bật server khi có dòng READY. Cần tối thiểu 100 ảnh chứa vũng nước thường và 100 nhãn wet pothole ở Train; 30 ảnh/20 nhãn ở mỗi Selection/Calibration/Test; ít nhất 100 ảnh có vết vá Train, 30 mỗi tập còn lại. Đây là ngưỡng vận hành đề xuất trước huấn luyện, không phải bảo đảm cỡ mẫu khoa học. Kiểm tra lại sau dedup, số mẫu có thể giảm. Dữ liệu mới phải có đủ nhóm quay độc lập và nhãn đầy đủ. Nếu không đủ, bổ sung nguồn mới, không hạ mục tiêu để báo đạt.

Khi local audit READY, nén toàn bộ thư mục RDD_EXTENDED_READY **gồm inputs/extra_images, inputs/extra_labels, inputs/extra.csv, plan/water_review.csv đã duyệt**; bỏ `.venv`, `__pycache__`, `work` cũ. Upload ZIP vào `~/vault`. Không upload nguyên 259MB cache nữa, không tải lại RDD2022/SVRDD nếu dữ liệu vault còn nguyên. Nếu có đủ toàn bộ ảnh cũ trên máy local, có thể chạy `prepare.py --root <thư_mục_RoadDamageDetection> --out prepared_local` để kiểm tra trước; manifest đã chuẩn bị chứa đường dẫn tuyệt đối, trên server vẫn phải xác minh và tạo lại prepared.

## 3. Triển khai server Jupyter

Trong terminal Jupyter:

```bash
cd ~/vault
unzip -o RDD_EXTENDED_READY.zip  # đổi đúng tên ZIP bạn đã nén sau review
cd RDD_EXTENDED_READY
source ~/vault/RoadDamageDetection/research2026/auto_yolo26s_v1/venv/bin/activate
python -c 'import torch,ultralytics; print(torch.__version__,ultralytics.__version__,torch.cuda.is_available())'
python code/audit_inputs.py
```

Môi trường cũ trong báo cáo là Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.212. Không tự pip upgrade. Nếu venv mất hoặc khác phiên bản, dừng và gửi log, không cài lại bừa khi máy đang tính phí. `prepare.py` kiểm SHA tất cả ảnh, tái tạo nhãn từ manifest, dedup; nếu pHash thuật toán cũ khác khi kiểm 64 ảnh thì tính lại tất cả (có thể lâu, làm offline nếu có ảnh); nếu thiếu ảnh hoặc phát hiện overlap RDD mới, dừng, không tự bỏ ảnh gốc để đổi benchmark. `locate_weights.py` tìm đúng SHA của ba checkpoint DetectionBench; có thể mất I/O, dùng thư mục weights hẹp nếu biết. Không thay checkpoint tùy ý.

Chạy nguyên pipeline phát triển, ví dụ **chỉ nếu số dư thật đủ** cho 180 phút làm việc cộng thời gian dự phòng:

```bash
SESSION_MINUTES=180 EPOCHS=5 BATCH=16 bash run_server.sh 2>&1 | tee run_server.log
```

`SESSION_MINUTES` là giới hạn mềm đã trừ thời gian tải/đóng server; không phải hard timeout. Script không tự tắt server. Nếu có lỗi hoặc dừng vì ngân sách, xem log, tải checkpoint, tắt server thủ công. Nếu chỉ muốn chạy bộ không kiến trúc (hoặc smoke ECA lỗi trước khi bắt đầu), dùng `MODELS="E0 E1 E2"` với thư mục work mới; không thay MODELS/EPOCHS/BATCH/seed/data sau khi bắt đầu một run. Khi resume chạy đúng lệnh cũ với SESSION_MINUTES mới. Checkpoint epoch*.pt lưu trên vault; chưa kiểm thử resume trên Ultralytics thật, nếu lỗi không xóa checkpoint. Trong trường hợp bị dừng giữa đánh giá, lane đó phải suy luận lại. Nếu script dừng giữa chừng, có thể chạy `python code/export_results.py --out RDD_EXTENDED_PARTIAL.zip` (nếu work đã có) và gửi log. Không tạo kết quả giả nếu chưa đủ điều kiện.

### Pipeline và ablation

| ID | Dataset / chiến lược | Kiến trúc |
|---|---|---|
| E0 | RDD2022 + replay ngẫu nhiên RDD để bằng số lượt ảnh | YOLO26s |
| E1 | RDD2022 + ảnh mới đã duyệt | YOLO26s |
| E2 | Như E1, thay tối đa 25% slot easy bổ sung theo strata bằng hard replay | YOLO26s |
| E3 | Cùng lịch ảnh E2 | YOLO26s + một ECA-inspired P3 |

Tất cả bắt đầu từ A0 đã hash. Cùng epochs (mặc định 5), batch, số slot mỗi epoch, optimizer AdamW, lr0 1e-4, 640, seed42, AMP, mosaic/mixup/cutmix/copy-paste=0, cosine, warmup .5. E0 replay chỉ để giữ số lượt cập nhật bằng nhau, không phải baseline RDD train đơn thuần. Chọn `last.pt` đúng ngân sách (không chọn best theo Test). Không bắt buộc giữ ECA. ECA wrap đúng nguồn P3 của head stride 8/16/32; kiểm tra forward đồng nhất với A0 thật và chạy smoke 8 Train + 4 Selection trước E3. Có smoke lưu/nạp lại `.pt` nhưng chưa thực hiện ở đây. `eca.py` cần nằm trên PYTHONPATH khi nạp checkpoint E3; không dùng plain Ultralytics không có module tùy chỉnh. `PYTHONPATH="$PWD/code:$PYTHONPATH"` (nếu unset, dùng `${PYTHONPATH:-}`).

HNM: dùng patch candidates đã tính offline, chạy A0 chỉ trên water Train đã duyệt, chọn nghi FP bằng IoA/IoU, reweight theo nguồn và strata target-presence/water, không loại wet-positive khỏi lịch. Không sử dụng dự đoán Test. Selection mới dùng 4.571 RDD Valid + SVRDD Haidian + nguồn nước Selection. Chỉ chọn một ứng viên nếu đạt mục tiêu với E0 và A0; đối chiếu ba YOLO gốc trên Selection, Calibration sau khi qua Selection. Nếu fail, HOLD và không đánh giá Test. Chỉ báo cáo các thành phần được chọn cuối cùng.

### Tiêu chí đã ghi trước trong protocol.json

- SVRDD crack-only FP chồng lấn vết vá (IoA≥.5, IoU mọi GT<.1, unmatched) tại Recall crack 20% giảm ≥10%.
- Số ảnh có cảnh báo nhầm vũng nước → D40 tại ngưỡng RDD R55 giảm ≥10%. Đây là locked/matched-RDD threshold, KHÔNG tuyên bố cùng Recall trên nước. Recall wet tăng ≥2 điểm %, Recall D40 tổng trên tập nước không giảm quá 2 điểm %.
- RDD FPPI tại Recall 55% không tăng so với E0/A0, Recall từng lớp không giảm quá 2 điểm %, mAP50 không giảm quá 2 điểm %, mAP50-95 không giảm quá 1 điểm %. FPPI RDD thấp hơn cả 3 checkpoint YOLO nguyên bản trên Selection và Calibration. Chỉ so sánh hệ thống hoàn chỉnh, không khẳng định ưu thế kiến trúc dưới cùng dữ liệu huấn luyện của các checkpoint công khai.
- FPS end-to-end batch=1 trên cùng 64 RDD Selection ảnh, warmup 8, median 3 lần; không giảm quá 10% so với A0. Đo thực trên cùng thiết bị. Không dùng số FPS ước tính.
- Nếu baseline không đạt Recall mục tiêu hoặc không có FP confuser để đo, chỉ số là không khả thi và gate HOLD; không tự đổi ngưỡng. Water D40 R5 chỉ là chẩn đoán, R55 RDD và R20 crack là chỉ số chọn chính.

### Giai đoạn kiểm thử cuối (chỉ sau khi work/gate.json passed=true)

Xem `work/selection_decision.json`, `work/gate.json`, `work/latency.json`, tải `RDD_EXTENDED_DEVELOPMENT_RESULTS.zip`. Chỉ sau khi xác nhận, chạy:

```bash
bash final_server.sh 2>&1 | tee final_server.log
```

`freeze` khóa checkpoint, protocol, code hash, manifest. `final` so sánh A0, E0, Proposed và YOLOv8s/26s/26m nguyên bản, dùng ngưỡng Calibration cố định, thêm kết quả matched recall và mAP, FPPI, FP vết vá, water alarm, wet Recall. Gói `RDD_EXTENDED_FINAL_RESULTS.zip` gồm trọng số, code và báo cáo CSV/JSON. Không điều chỉnh tham số sau Test. SVRDD và WaterFilled đã tham gia nghiên cứu trước, nay một phần tham gia train; phần Xicheng/WaterFilled Test là **held-out lịch sử**, không gọi toàn bộ là External Test độc lập. Tập mới từ nguồn chưa sử dụng và nhóm quay độc lập là kiểm chứng tốt hơn; cần lưu provenance. Nguồn DetectionBench chưa xác minh hoàn toàn exposure Train/Test.

## 4. Dự toán chi phí

Log A0 trước đây 8 epoch hết 2506,76 giây ≈5,22 phút/epoch trên RTX PRO 6000 Blackwell. Dataset mới và ECA có thể chậm hơn, GPU hiện tại chưa biết. Với 4×5=20 epoch, giả định 6–8 phút/epoch, riêng training ~120–160 phút (24–32 token ở 12 token/h). Tính thêm kiểm tra I/O, smoke, A0/3 baseline, Selection/Calibration và xuất file: dự trù sơ bộ 3–5 giờ (36–60 token), chưa gồm final, có thể cao hơn. Không coi đây là đo thực tế. Nếu chỉ còn 8 token (~40 phút) thì không đủ chạy 4 nhánh; ưu tiên dùng GPU miễn phí hoặc nạp thêm tài nguyên, không mở server chỉ để tải dataset. Server tính cả CPU/idle/download. Luôn dành thời gian tải kết quả và tắt server.
