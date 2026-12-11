# Kế hoạch chính thức — RDD2022 + PaveTrack + YOLO26s-HNM
Ngày chốt: 11/12/2026. Trạng thái: APPROVED_PLAN / NOT_IMPLEMENTED / NOT_TRAINED.
Tài liệu này thay thế hướng MCAT 9–10 lớp, TTA/WBF trong kế hoạch 10/12. Giữ nguyên các kết quả lịch sử. Không tuyên bố hiệu quả mới trước khi thực nghiệm.

## 1. Mục tiêu và phạm vi
Đề tài: Nâng cao khả năng phát hiện hư hỏng mặt đường bằng phương pháp khai thác mẫu âm khó trên dữ liệu đa nguồn.
Mục tiêu chính: giảm False Positive (FP) tại cùng Recall; phụ: cải thiện Precision, F1, mAP và tổng quát hóa. Duy trì Recall từng lớp và FPS. Giữ YOLO26s nguyên bản, loss mặc định, ba lớp đầu ra. Không Attention, sửa backbone, TTA/WBF, LE-FPR hay lớp hỗ trợ trong phương pháp mới. Không yêu cầu gán nhãn thủ công hàng loạt.
Đóng góp ứng dụng: chuẩn hóa dữ liệu đa nguồn, khai thác mẫu âm sai dựa trên dự đoán mô hình nền, lấy mẫu có trọng số, đánh giá lỗi nền và confuser. HNM là kỹ thuật có sẵn, không tuyên bố phát minh mới.

## 2. Dataset và split
| Nguồn | Train dự kiến | Val dự kiến | Test dự kiến | Tổng |
|---|---:|---:|---:|---:|
| RDD2022 V2 locked | 26.870 | 5.757 | 5.758 | 38.385 |
| PaveTrack China | 35.000 | 7.500 | 7.500 | 50.000 |
| Kết hợp | 61.870 | 13.257 | 13.258 | 88.385 |
Số liệu ứng viên trước audit, loại trùng và kiểm provenance; chưa kiểm ZIP PaveTrack thật. Dùng China OD, không dùng PD hoặc US mặc định. RDD giữ split V2 nếu phù hợp lịch sử trọng số; PaveTrack giữ split chính thức nếu không rò rỉ. Đối chiếu cả lịch sử Train/Val của V1/M1, V2/A0 và checkpoint đối chứng. Loại/đánh dấu ảnh đã bị mô hình thấy trước khỏi đánh giá độc lập; nếu không thể dựng split sạch cho A0 thì M1/M2 cùng dùng init YOLO26s pretrained chung có provenance rõ hơn. RDD Test lịch sử không phải blind. PaveTrack Test chỉ coi độc lập khi xác minh. SVRDD (7.903 ảnh theo manifest cũ) và WaterFilled (625 ảnh/1.003 GT D40) đã được đánh giá trước; báo cáo ngoại miền lịch sử, không gọi blind. WaterFilled chỉ đánh giá pothole, không tự suy diễn nhãn wet/dry.
Mapping:
| ID | Tên | RDD | PaveTrack |
|---|---|---|---|
| 0 | Crack / Vết nứt | D00,D10 | Crack |
| 1 | Alligator crack / Nứt chân chim | D20 | Alligator crack |
| 2 | Pothole / Ổ gà | D40 | Pothole |
Các lớp PaveTrack patched crack, patched alligator crack, patched pothole, puddle, manhole, speed bump, street waste: bỏ khỏi nhãn TRAIN ba lớp, giữ ảnh và metadata/annotation gốc phục vụ kiểm tra và đánh giá. Không thêm lớp phụ, không cần khôi phục XML RDD để train mặc định. Không yêu cầu nhãn confuser cho HNM. Giữ mọi box mục tiêu trong ảnh hỗn hợp; file nhãn rỗng chỉ khi không có mục tiêu theo annotation tin cậy. Kiểm định tương thích định nghĩa, đặc biệt ổ gà chứa nước, vết vá còn hỏng, D01/D11/Block crack nếu gặp XML gốc: không coi hư hỏng thật là nền. Không tự điền nhãn thiếu. Cách ly nguồn/ảnh mơ hồ; audit không thể bảo đảm hoàn toàn nhãn đầy đủ.
Audit tự động: ảnh decode, nhãn/ID/box hợp lệ, SHA256 và pHash (radius 4 ứng viên), nhóm tuyến/quay nếu có, trùng xuyên nguồn/split (ưu tiên bảo vệ test, val, train), class/source balance, tỷ lệ empty, lịch sử train. Không coi pHash là chứng minh độc lập. Không sửa ảnh gốc, dùng symlink/hardlink hoặc đường dẫn phù hợp. Lưu data.yaml, manifest có source/split/path/hash/group, mapping, dropped/reasons, thống kê nhãn trước/sau, nhãn confuser riêng, hash dataset lock. Không commit ảnh, weights, cache, token hoặc URL tải có thông tin xác thực.
Nguồn: RDD2022 https://doi.org/10.1002/gdj3.260 ; DetectionBench https://github.com/dronefreak/DetectionBench ; PaveTrack https://doi.org/10.1038/s41597-025-05748-5 ; data https://doi.org/10.57760/sciencedb.20383 ; metadata https://github.com/large-road-damage-datalake/pavetrack-object-detection ; SVRDD https://doi.org/10.1038/s41597-024-03263-7 ; WaterFilled https://data.mendeley.com/datasets/tp95cdvgm8/1 .

## 3. Baseline và mining
Tận dụng A0 (V2), DB YOLOv8s, YOLO26s, YOLO26m, RF-DETR Small; Medium nếu đủ tài nguyên. Kiểm class order từng checkpoint; map A0 cũ [D00,D10,D20,D40] -> [0,0,1,2]. Quy tắc xử lý duplicate sau mapping phải giống nhau, công khai và khóa trước test. Đánh giá Val trước, không tune trên Test.
Mining một lần trên TRAIN của cả hai nguồn bằng A0 (hoặc miner được ghi rõ nếu provenance yêu cầu đổi). Cache raw predictions, image ID, weights hash, inference args, mapping hash. Chỉ giữ ứng viên FP nền: conf >=0.25, IoU với MỌI GT mục tiêu <0.1; lọc duplicate, lỗi định vị, nhầm lớp, box bao chứa/chồng lấn vùng GT (kiểm IoA để tránh IoU thấp giả do box nhỏ/lớn), mẫu nghi ngờ missing labels. Các điều kiện này là heuristic bảo thủ, không xác nhận tuyệt đối FP. Không cần nhãn confuser hay quy định trước cặp lỗi; metadata PaveTrack chỉ hỗ trợ kiểm tra/chấm nhóm.
Điểm ảnh H_i = sum(confidence_j) trên các FP nền đủ điều kiện. H_i=0 nếu không có ứng viên. Chuẩn hóa bằng phân vị trong từng nguồn trên điểm dương (giữ zero=0, xử lý ties cố định, nguồn không có mẫu khó thì tất cả zero), tạo Hhat trong [0,1]. Trọng số w_i=1+lambda*Hhat_i; lambda=1 mặc định thử nghiệm, w trong [1,2]. Lấy mẫu theo trọng số, không đổi loss. Cố định số lượt ảnh/epoch và ngân sách update bằng M1, kiểm soát tỷ lệ nguồn và số mẫu dương/per-class; nếu áp dụng quota nguồn/lớp thì M1 dùng cùng quota, chỉ khác trọng số HNM. Không sao chép ảnh vật lý. Kiểm reproducibility, distribution thật, không chỉ tin sampler config. Lưu HNM CSV (source,id,FP counts,scores,reason,weight), cache, sampler stats và seed; kiểm tra mẫu minh họa để audit.
Ngưỡng mining, lambda và quy tắc bảo thủ là giá trị khởi đầu chưa chứng minh tối ưu; không điều chỉnh trên Test. Không tự tăng số vòng/thử hàng loạt.

## 4. Training và ablation
| Run | Init | Data | Sampling | Vai trò |
|---|---|---|---|---|
| M0/A0 | lịch sử | RDD cũ 4 lớp | lịch sử | baseline hệ thống, map output 3 lớp |
| HNM_M1 | cùng checkpoint init 3 lớp | RDD+PaveTrack | đồng đều trong quota đã khóa | đối chứng đa nguồn |
| HNM_M2 | cùng checkpoint init 3 lớp | RDD+PaveTrack | HNM có trọng số | phương pháp đề xuất |
Dùng tên HNM_M1/M2 để không nhầm M1 lịch sử V1. Tạo một checkpoint init 3 lớp, verify transfer tensor 4->3, class head khởi tạo phù hợp; hash và dùng chung cho M1/M2. M1/M2 cùng seed, split, augment, optimizer, batch, LR, số lượt ảnh, bước cập nhật và lịch LR; chỉ khác trọng số lấy mẫu. Dùng cùng quy tắc chọn checkpoint trên Val; không chọn M2 theo test.
Cấu hình ứng viên: imgsz640, batch16, epochs10 mỗi run, AdamW, lr0=1e-4, seed42, AMP, no freeze, mosaic/mixup/cutmix/copy_paste=0, loss mặc định. Workers theo môi trường (0 ứng viên cũ); xác minh scheduler/warmup, early stopping không làm lệch số step. Smoke ~1% (đủ cả lớp và hai nguồn, có mẫu khó) kiểm forward/backward, transfer, sampler, VRAM, val, checkpoint/resume. Đo tốc độ và chốt ngân sách trước main. Lưu checkpoint mỗi epoch, args, versions, results CSV, hashes, sampler RNG/state và epoch, resume last.pt (optimizer + sampler state hoặc lịch epoch tái lập), không resume bừa từ best.
Hai run chính cần thiết để tách hiệu quả HNM. RDD-only cùng init/step là ablation mở rộng nếu đủ tài nguyên. Nếu chỉ train M2, chỉ kết luận hiệu quả tổng thể so A0, không quy riêng cho HNM hoặc data fusion. Không tự tuyên bố cải thiện so checkpoint train khác.
Ước tính từ A0 lịch sử ~5,2 phút/epoch, dataset ứng viên ~2,3x, ~12 phút/epoch chưa đo. 2*10*12=240 phút training; cộng mining/audit/eval 60 phút giả định + tải còn ~100 phút ở tốc độ cũ = ~400 phút (~80 token ở 12 token/h). Dự toán không cam kết, không gồm training comparator; thêm dự phòng. Số dư hiện tại chưa xác nhận. CPU cũng bị tính token trên server; chuẩn bị code và self-test offline trước. Nếu thiếu ngân sách, giảm số bước của cả M1/M2 trước khi lock, không làm lệch ablation.

## 5. Validation, nghiệm thu, lock
Chấm 3 lớp, IoU match 0.5 cho TP/FP, one-to-one matching theo confidence; AP50/AP50-95 101-point theo protocol thống nhất. P/R/F1 và FPPI=FP/số ảnh tại ngưỡng cố định được chọn trên Val, thêm per-class recall/AP và negative-image alarm rate. FP tại cùng Recall (micro theo TP/GT, báo thêm từng lớp; dùng các điểm R50/R55/R60 nếu đạt), nếu không đạt ghi N/A, không ép nội suy vượt max recall. Phân biệt matched-recall curve mô tả trên test với ngưỡng triển khai đã khóa từ Val. Khóa tập so sánh, recall targets và metric trước test, tránh cherry-pick.
Điều kiện đề xuất M2 vs M1: giảm FP >=10% tại recall tham chiếu đã khóa (kỳ vọng 15–25%); Precision không giảm tại operating point so sánh; Recall từng lớp giảm không quá 2 điểm %; mAP50 giảm không quá 0,5 điểm %, mAP50-95 giảm không quá 1 điểm %; FPS không giảm đáng kể trên cùng thiết bị; xem kết quả riêng từng nguồn, không để aggregate che suy giảm lớn. Các giá trị là guardrail đề xuất, cần chốt trước Test; không đảm bảo đạt. Nếu M2 không đạt trên Val, không promote; giữ M1/A0 phù hợp hoặc đánh dấu thử nghiệm không đạt. Chỉ tune Train/Dev/Val. Không dùng internal/external Test để cứu cấu hình. Lưu model/hash, thresholds, mapping, evaluator, split, config lock và lý do chọn.

## 6. Test và so sánh
Sau khi lock, đánh giá RDD Test (ghi rõ lịch sử/provenance), PaveTrack Test, Combined Test, Confuser Test (subset PaveTrack Test có nhãn nhiễu), SVRDD và WaterFilled. Báo cáo từng nguồn; WaterFilled chỉ pothole. Không cộng subset confuser như tập độc lập. So DB YOLOv8s/26s/26m/RF-DETR Small/Medium nếu có, A0, M1, M2 trên cùng ảnh, ba lớp, quy tắc matching, max_det/score floor hợp lý và thiết bị FPS. Chuyển class order theo checkpoint; ghi mọi khác biệt postprocess gốc, precision, input size. Đo batch1 warmup, median/p95 latency, model-only và end-to-end app riêng; không đồng nhất FPS A/B hai lượt với FPS single. Parameters/GFLOPs, size.
Confuser FP: chỉ xét dự đoán không match TP, không thuộc lỗi localization/duplicate gần GT theo rule đã khóa, IoA theo prediction với confuser >=0.5 và IoU mọi GT target <0.1 (rule bảo thủ; xử lý overlap/đa nhãn bằng quy tắc cố định). Thống kê FP theo nhóm và theo lớp dự đoán, mẫu số số confuser/ảnh chứa confuser, số bị cảnh báo; không tính trùng khi tổng hợp. Không coi mọi FP trong ảnh có vũng nước là FP do vũng nước. Không coi nhãn confuser là nguyên nhân nhân quả chắc chắn. Nhãn thiếu cần ghi hạn chế.
Bảng chính: model, P/R/F1, mAP50, mAP50-95, FP/FPPI @ matched recall, per-class recall, FPS. Bảng nhóm: patched crack/alligator/pothole, puddle, manhole, speed bump, street waste, FP nền khác; A0/M1/M2 và giảm %. Ablation M1 vs M2 là kiểm chứng chính; A0 lịch sử không phải đối chứng equal-training. Checkpoint comparator nguồn train/overlap chưa rõ: so hệ thống trên tập chung, không khẳng định kiến trúc vượt trội công bằng. Không so mAP công bố 4/10 lớp trực tiếp với 3 lớp. Một seed hạn chế độ tin cậy; bootstrap nhóm ảnh nếu khả thi, không thay multi-seed.

## 7. Triển khai và bàn giao
Root ~/vault/RoadDamageDetection/HNM/ (mới, chưa xác nhận tồn tại). Tách configs/, dataset/, scripts/, mining/, runs/, evaluation/, reports/, exports/. Repo chứa source/config/docs; vault chứa ảnh/weights/cache, không ghi đè lịch sử.
Script dự kiến (CHƯA CÓ): 01_audit_dataset.py, 02_prepare_dataset.py, 03_evaluate_baseline.py, 04_mine_hard_negatives.py, 05_prepare_sampler.py, 06_train_baseline.py, 07_train_hnm.py, 08_select_model.py, 09_evaluate_test.py, 10_benchmark.py, 11_export_report.py, run_all.py. Các helper hiện có chỉ dùng lại sau kiểm thử; train.py hiện không có HNM sampler. Không chạy legacy ECA/HNM hay MCAT/TTA làm pipeline mới. run_all cần trạng thái từng stage, cache hash, resume, kiểm disk/budget, fail-closed khi audit/lock không đạt; không tự chạy test khi Val chưa nghiệm thu.
Checklist:
- [ ] Tải tiếp PaveTrack_OD và kiểm ZIP/layout/ID/split/license.
- [ ] Audit RDD hiện có, provenance và checkpoint; chuẩn hóa 3 lớp; khóa split.
- [ ] Chuẩn bị môi trường, miner, comparator; implement HNM/sampler và unit/synthetic tests offline.
- [ ] Smoke end-to-end (GPU thực), kiểm thời gian và khóa ngân sách.
- [ ] Mine TRAIN và kiểm cache/weight/sampler.
- [ ] Train HNM_M1/M2, save/resume.
- [ ] Nghiệm thu Val, lock model/threshold/evaluator; nếu fail không promote.
- [ ] Test/benchmark theo nguồn và confuser, xuất bảng/ảnh lỗi/biểu đồ.
- [ ] App tiếng Việt 3 lớp: ảnh/video/webcam, A/B M1 vs M2 cùng frame (hai lượt inference), báo GT nếu có; nghiệm thu live và FPS.
- [ ] Xuất best/last.pt, config, manifest/hash, logs, CSV, model card, báo cáo và source tái lập.
Báo cáo 10 phút: vấn đề 1p, dataset 2p, HNM 2,5p, kết quả 3p, demo 1p, kết luận 0,5p. Chỉ trình bày phương pháp cuối được kiểm chứng và ablation; giữ thất bại trong archive. Nếu fail, báo trung thực, không bịa kết quả.
## 8. Blockers hiện tại
PaveTrack tải dở theo hồ sơ cũ (2,5 GiB/28,14 GiB), trạng thái hiện tại chưa kiểm trên server; layout/IDs/split thật chưa xác nhận. Chưa có HNM sampler/pipeline mới, chưa chạy GPU, chưa có kết quả mới. Hướng dẫn tải, đường dẫn, hash và môi trường xem JUPYTER.md; dữ liệu và checkpoint ngoài Git. Không thuê server chỉ để viết code hoặc test logic không cần dữ liệu thực.
