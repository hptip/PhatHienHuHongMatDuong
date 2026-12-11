# Bàn giao đồ án RDD — cập nhật 11/12/2026

**Chiến lược hiện hành:** [HNM_PLAN.md](HNM_PLAN.md) là tài liệu ưu tiên. Nội dung lịch sử bên dưới vẫn được giữ; kế hoạch MCAT/TTA cũ đã thay thế bằng 3 lớp + HNM.

## Đọc trước khi tiếp tục
Đồ án sinh viên, không bắt buộc đóng góp kiến trúc mới hay nghiên cứu bài báo. Mục tiêu: tăng độ chính xác, giảm nhầm vết vá/vết nứt và vũng nước/ổ gà; app tiếng Việt ảnh, video, webcam, so sánh A/B. Báo cáo 10 phút tập trung dataset, training, kết quả. Không chạy lại hàng loạt thí nghiệm cũ; ưu tiên hai run HNM_M1/M2 cùng điều kiện để tách hiệu quả HNM. Không đảm bảo cải tiến trước khi đo.

## Tình trạng tại thời điểm bàn giao
- Server thuê tính 12 token/giờ kể cả idle/download/CPU. Trước phiên tải PaveTrack còn 2,7 token, đã chạy khoảng 9 phút 38 giây rồi Ctrl+C. Số dư hiện tại chưa xác nhận. Không mở server khi chưa có ngân sách và kế hoạch.
- PaveTrack_OD.zip đã lưu 2,5 GiB tại ~/vault/RoadDamageDetection/datasets/PaveTrack. Tổng 30.216.743.589 byte, HTTP GET Range trả 206; HEAD 404 không có nghĩa GET lỗi. Dừng tại 2532 MiB, tốc độ khoảng 4,38 MiB/s, còn khoảng 100 phút tải ở tốc độ cũ (~20 token). Không xóa phần đã tải. Chưa kiểm tra ZIP hoàn chỉnh, chưa train PaveTrack.
- RDD2022 đã có dữ liệu cũ, 38.385 ảnh trong manifest V2: 26.870 train, 5.757 valid, 5.758 test. Đây là split riêng đã khóa, khác số liệu split ban đầu. RDD gốc có nhãn ngoài 4 lớp nhưng phiên bản DetectionBench đã lọc; không tự giả định XML gốc tồn tại. Cần audit XML gốc nếu có.
- SVRDD 7.903 ảnh, WaterFilled 625 ảnh/1.003 nhãn D40. Dữ liệu có trên manifest cũ, hiện diện trên server cần kiểm tra nhanh khi mở lại. WaterFilled không tách wet/dry. Không gọi các tập từng dùng để phát triển là blind test.
- PaveTrack China công bố 50.000 ảnh, cả OD 51.012 gồm US. Ưu tiên China (10 lớp), dùng split gốc nếu không trùng; giữ US riêng vì taxonomy khác. 88.385 ảnh ứng viên từ China + RDD, không phải số train thực tế.

## Phiên bản đã có
1. Baseline học kỳ: YOLO26s/m RDD 4 lớp. Các thử nghiệm thay backbone/attention ERCD, FasterGeo không cho cơ sở chọn cuối; không tiếp tục mặc định.
2. V1/M1, V2/A0: V2 chọn A0 (fine-tune 8 epochs từ M1, không phải kiến trúc mới), A1 sửa loss, A2 crop, A3 kết hợp không được chọn. V2 status PARTIAL_NOT_FINAL. CNR/PaveTrack chưa chạy do dữ liệu thiếu.
3. V3/V3.1: hậu xử lý FPR, deep verifier, cache; V4–V4.6 chọn hai module LightGBM. LE-FPR là tên trình bày CA-FPR V4.6; không học pixel hoặc confuser labels trực tiếp. Bốn hồi quy box + classifier mẫu khó + quality regression; 60 đặc trưng dự đoán; strength 0,5, offsets lớp. Chỉ A0 được áp dụng phương pháp cuối. Không dùng LambdaRank đã lưu như module đã chọn.
4. App A/B: một lượt YOLO A0, nhánh B hậu xử lý cùng dự đoán. Cache 1.186 Calibration tính lại được 967 TP mỗi bên, 397→319 FP (-19,65%). Backend/mock và cú pháp đã qua; live YOLO, Windows, webcam/video, FPS chưa nghiệm thu. Không có ảnh trong cache. App cũ không dùng được trực tiếp cho model 3/9/10 lớp mới.
5. RDD_EXTENDED_READY_OFFLINE: gói thử 4 lớp, SVRDD/WaterFilled, ECA P3 nhẹ +3 tham số, HNM; CPU test ECA và mock pass, tích hợp YOLO thật chưa test. **Không chạy pipeline cũ mặc định** vì yêu cầu kiểm duyệt nước và cấu hình không phù hợp kế hoạch PaveTrack mới.
6. Kế hoạch mới đã chốt 11/12: RDD2022 + PaveTrack China, 3 lớp, khai thác FP nền trên Train, lấy mẫu HNM có trọng số. Hai run đối chứng M1/M2 cùng init và steps. Không TTA/WBF, không lớp phụ, không sửa loss. Chưa có kết quả training mới.

## Kết quả đã xác nhận, không phải kết quả PaveTrack
RDD Test lịch sử, 5.758 ảnh/8.813 GT, 4 lớp, Recall 55% (4.848 TP):
| Model | FP | Precision | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLOv8s DB | 2503 | 65,95% | 63,17% | 34,57% |
| YOLO26s DB | 2541 | 65,61% | 62,35% | 33,93% |
| YOLO26m DB | 2483 | 66,13% | 62,17% | 33,52% |
| A0 | 2228 | 68,51% | 62,99% | 34,12% |
| LE-FPR | 1879 | 72,07% | 64,17% | 33,59% |
FP giảm 15,66% so A0, nhưng mAP50-95 giảm 0,53 pp. Locked thresholds: A0 0,31146878004074097; LE-FPR 0,2790414772816785. FP 2007→1661, Recall 53,682%→53,035%. Tỷ lệ ảnh âm có cảnh báo lại tăng nhẹ; không tuyên bố giảm mọi lỗi.
SVRDD R20: 1612→1581 FP (-1,92%), mAP50 23,65→23,04%; WaterFilled max greedy recall 7,78→7,68%, tại ngưỡng khóa cả hai chỉ 3 TP. Đây là lý do đổi hướng sang dữ liệu và nhãn gây nhiễu, không phải tối ưu thêm geometry. Không so mAP 4 lớp cũ với 3 lớp mới. Test cũ đã được xem; nguồn train DetectionBench chưa rõ overlap. Chỉ so hiệu quả hệ thống, không tuyên bố ưu thế kiến trúc công bằng.

## Tệp gốc cần giữ ngoài Git
- RDD26S_V2_FINAL_RESULTS(1).zip (server thường tên RDD26S_V2_FINAL_RESULTS.zip): FINAL/best.pt là A0, reports/, training/, reproducibility/rdd_locked.json, final_lock.json, manifests/. Bản V2 có A0 thật và manifest, không chứa đầy đủ ảnh.
- RDD_V4_CACHE.zip (~271 MB): dự đoán A0/M0/M1/3 DB trên 4 miền, features 78D chỉ A0/SVRDD.
- RDD_CA_FPR_FINAL_PHASE3_PHASE4.zip: CA_FPR_FINAL/{code,frozen,results,prior}, SHA256SUMS. best.pt một mình là A0, cần model.joblib và config để dùng LE-FPR.
- RDD_LE_FPR_APP_AB.zip: app.py, web/index.html, code/, frozen/, data/, SETUP_CPU.bat, SETUP_CACHE_ONLY.bat, RUN_APP.bat. Cache-only không cần GPU. Chạy Windows local không cần thuê server.
- RDD_EXTENDED_READY_OFFLINE.zip: công cụ thử HNM/ECA 4 lớp, không phải pipeline PaveTrack.
- RDD_Bao_cao_trong_tam_10_phut.docx: báo cáo lịch sử LE-FPR, cần cập nhật sau model mới.
- RDD26S_V3_FPR_50TOKEN.zip, RDD26S_V31_DEEP_FPR.zip, RDD_V4_OFFLINE_8TOKEN.zip và kết quả V3–V4.6: lưu trữ, không chạy lại mặc định.
Tải và giữ các ZIP đầy đủ (nếu chưa có) từ cuộc trò chuyện gốc hoặc bản sao bàn giao. Repo public không chứa ảnh, cache, trọng số hoặc manifest ảnh đầy đủ; không suy diễn rằng có thể tải chúng từ GitHub.

## Thứ tự công việc khi tiếp tục
Đọc docs/HNM_PLAN.md trước, rồi docs/JUPYTER.md và docs/NEXT.md. Tải tiếp ZIP và audit, chuẩn hóa 3 lớp, kiểm provenance/split, triển khai HNM và sampler offline, smoke test, mine Train, train HNM_M1/M2 cùng điều kiện, nghiệm thu Val và lock trước Test. Xuất benchmark theo nguồn, confuser FP, app và báo cáo. Không chạy MCAT/TTA cũ làm kế hoạch chính. Nếu chỉ train một model không quy cải thiện riêng cho HNM.

## Prompt cho AI khác
Đọc README, HNM_PLAN, HANDOVER, JUPYTER, NEXT, các file archive. Không bắt người dùng chạy lại toàn bộ thí nghiệm. Không hỏi lại thông tin đã có. Nếu cần xác minh server chỉ chạy kiểm kê ngắn, không bật GPU để download. Bám sát mục tiêu và ngân sách, không dùng test để tune, không bịa kết quả. Khi người dùng gửi log, tiếp tục từ bước đang dở. 
