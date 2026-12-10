# CA-FPR – Báo cáo kết quả chốt mô hình (giai đoạn 3–4)

**Trạng thái: FROZEN / FINAL EVALUATION COMPLETE.** Giữ A0 và hai module hậu xử lý đã chọn. Không sửa cấu hình sau khi xem Test. Tiêu chí 10% được sửa sau các thử nghiệm thăm dò và trước lần kiểm tra Calibration V4.6; kết quả mang tính hồi cứu, không phải blind test mới.

## Phương pháp
Hiệu chỉnh tâm/chiều rộng/chiều cao box bằng 4 hồi quy LightGBM, dùng hệ số 0,5. Đặc trưng 60 chiều từ dự đoán; không dùng pixel và không dùng nhãn vết vá trong phương pháp cuối. Bộ xếp hạng học ưu tiên mẫu khó quanh ngưỡng Fit và hồi quy chất lượng định vị; trung bình hai logit làm bằng chứng bổ sung, hệ số 0,5 và bốn offset lớp cố định. LambdaRank là ứng viên chưa chọn, không thuộc phương pháp cuối. A0 không được huấn luyện lại. Fit 3.410, Selection 1.161, Calibration 1.186 ảnh RDD2022. Confidence cố định CA-FPR: 0,2790414772816785.

## Validation tại R55
A0 481/397 FP (Selection/Calibration); box-only 481/375; rank-only 437/353; combined 420/319. Giảm 12,68% và 19,65%, qua guard mAP, Recall từng lớp và nhiều mức Recall; thấp hơn ba YOLO gốc ở cả hai tập. Rank-only được fit trên Fit chưa sửa box. Cùng cấu hình strength/fit-only anchoring; không thêm tìm kiếm tham số. Chỉ hai module được giữ.

## RDD2022 Test, 5.758 ảnh, 8.813 nhãn
| Mô hình | FP R55 | FPPI | Precision R55 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| YOLOv8s |2503|0.43470|65.95%|63.17%|34.57%|
| YOLO26s |2541|0.44130|65.61%|62.35%|33.93%|
| YOLO26m |2483|0.43123|66.13%|62.17%|33.52%|
| A0 |2228|0.38694|68.51%|62.99%|34.12%|
| CA-FPR |1879|0.32633|72.07%|64.17%|33.59%|
TP bằng 4.848 ở R55. Giảm 15,66% FP so với A0; D00 tại R45: 712 xuống 627 (-11,94%). R50: 1573 xuống 1389; R60: 3270 xuống 2813. Tại ngưỡng Calibration, FP 2007 xuống 1661 (-17,24%), Recall 53,682% xuống 53,035%. Paired pHash cluster bootstrap 3000 lượt: CI95 chênh lệch FPPI [-0.06849,-0.05223], Recall [-1.034,-0.267] điểm %. Đây là CI của ngưỡng cố định, không phải matched-recall CI. Tỷ lệ ảnh không nhãn mục tiêu có ít nhất một cảnh báo ở ngưỡng cố định tăng nhẹ 7,26% lên 7,31%; không tuyên bố giảm số ảnh cảnh báo sai. mAP50-95 giảm 0,53 điểm % so với A0, không tốt nhất trong bảng.

## Kiểm thử ngoài miền (không tái hiệu chỉnh)
SVRDD 7.903 ảnh: R20 FP A0 1612, CA-FPR 1581 (-1,92%); YOLOv8s 1739, YOLO26s 1539, YOLO26m 1363. mAP50 giảm 23,65% xuống 23,04%. Tại threshold đã khóa, FP 2577 xuống 2375 (-7,84%), Recall 24,76% xuống 24,25%. Xicheng 990 ảnh: R20 126 xuống 121 (-3,97%), tốt hơn ba đối chứng tại R20, nhưng CI95 fixed FPPI chứa 0. SVRDD đã từng dùng trong phát triển các phiên bản trước; phương pháp chốt hiện tại chỉ fit trên RDD.
WaterFilled 625 ảnh/1003 nhãn D40: tất cả mô hình không đạt R20 trong cache. CA-FPR và A0 chỉ đạt 3 TP ở ngưỡng cố định (Recall 0,299%); FP 14 lên 15. Tại R5, FP 392 xuống 385; recall tối đa theo ghép greedy trên tập dự đoán giảm 7,78% xuống 7,68%. Chỉ đánh giá lớp D40 vì nhãn dataset chỉ có ổ gà; không kết luận về các lớp khác trên WaterFilled.

## Giới hạn và sử dụng báo cáo
Có cải thiện rõ trên RDD2022 so với A0 và các checkpoint gốc; không vượt trội toàn bộ dataset/metric. Tập Test từng được quan sát, tiêu chí giảm FP đã thay đổi, provenance huấn luyện DetectionBench chưa xác minh; các baseline có thể chồng lấn split gốc và split mới. Không chứng minh ưu thế kiến trúc khi huấn luyện bằng cùng protocol. RF-DETR không có cache tương ứng. Không đo FPS hoặc chạy ảnh mới; 60 ảnh cache, 1996 box đối chiếu hậu xử lý, sai lệch 0. Không thuê server thêm. Chỉ báo cáo phương pháp cuối và ablation hai module; không cần đưa tất cả phiên bản thăm dò vào báo cáo chính.
