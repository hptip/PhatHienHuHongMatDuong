# Hướng phát triển đã thống nhất (chưa thực nghiệm)
Mục tiêu: 3 lớp cần phát hiện (Crack, Alligator crack, Pothole). Các lớp phụ giúp giảm nhầm, không phải output mặc định của app. Giữ YOLO26s nguyên bản; một lần fine-tune chính nếu có thể. Không tự khẳng định phương pháp chắc chắn cải thiện. TTA/WBF là kỹ thuật ứng viên không cần train thêm nhưng tốn latency; chỉ giữ nếu Validation tốt.

## Dữ liệu và nhãn
Nguồn:
- RDD2022 https://doi.org/10.1002/gdj3.260 ; DetectionBench https://github.com/dronefreak/DetectionBench
- PaveTrack https://www.nature.com/articles/s41597-025-05748-5 ; data https://doi.org/10.57760/sciencedb.20383 ; metadata https://github.com/large-road-damage-datalake/pavetrack-object-detection
- SVRDD https://www.nature.com/articles/s41597-024-03263-7 ; https://zenodo.org/records/10100129
- WaterFilled https://data.mendeley.com/datasets/tp95cdvgm8/1
PUOD-3K không tải được, bỏ khỏi kế hoạch. Không yêu cầu người dùng kiểm duyệt hàng nghìn ảnh. Dùng nhãn gốc học thuật, audit tự động và mẫu đại diện; giấy phép bài báo không mặc nhiên là quyền phân phối mọi ảnh.

PaveTrack China công bố 10 lớp: crack, alligator crack, pothole, patched crack, patched alligator crack, patched pothole, puddle, manhole, speed bump, street waste. RDD XML có báo cáo 11 tên gồm D00,D10,D20,D40,D01,D11,D43,D44,D50,Repair,Block crack; cần kiểm đếm thực tế và định nghĩa theo nguồn, không giả định có đủ 11 trong bản DetectionBench. D01/D11 là nứt ở khe nối, không phải mọi khe nối bình thường. Block crack cũng có thể là hư hỏng.
Mapping ứng viên 9 lớp:
0 Crack (D00/D10)
1 Alligator crack (D20)
2 Pothole (D40)
3 Repair (Repair và 3 patched)
4 Puddle
5 Manhole (D50 nếu xác nhận)
6 Road marking (D43/D44: vạch mờ, không phải mọi vạch)
7 Speed bump
8 Street waste
Chưa chốt mapping D01/D11/Block crack. Không tự bỏ nhãn thật rồi coi nền sạch. Giữ 10 lớp PaveTrack cũng khả thi nếu không ánh xạ Repair chung vào sai loại. Quyết định sau audit, lưu mapping rõ ràng. Không sử dụng id dự đoán cũ như id mới.

**Missing labels:** RDD không gán đủ các lớp hỗ trợ, PaveTrack cũng có taxonomy khác. Gộp trực tiếp 9/10 lớp là thí nghiệm đơn giản, nhưng nhãn thiếu gây supervision mâu thuẫn; audit trước. Nếu thiếu quá nhiều, ưu tiên baseline 3 lớp trên cả hai nguồn (giữ ảnh có confuser, các box hư hỏng thật), hoặc hai giai đoạn 3 lớp đa nguồn → 10 lớp PaveTrack, không bắt buộc. Không tuyên bố one-stage đã giải quyết missing labels. Đừng ép mô hình bỏ hết vùng nước; pothole chứa nước vẫn là hư hỏng. Nếu puddle định nghĩa không rõ, chỉ báo cáo nhầm theo nhãn dataset.

## So sánh tối thiểu
Một model chính mới + A0 + DB YOLOv8s/26s/26m sẵn có, cùng test, thống nhất 3 lớp; A0 4 lớp: 0,1→0;2→1;3→2. Đối chứng cần kiểm class order thật từng checkpoint. Gộp D00/D10 có thể tạo box trùng; quy tắc xử lý duplicate áp dụng thống nhất và ghi rõ, không lén giảm FP. Hệ thống mới chỉ xuất ba lớp mục tiêu sau suy luận; không dùng nhãn thật để chọn class. PaveTrack Test giữ cả nhãn confuser để chấm. RDD Test cũ và SVRDD/WaterFilled là kiểm chứng lịch sử, không blind test. WaterFilled chỉ đánh giá pothole. Không dùng mAP 4 lớp/10 lớp công bố để so trực tiếp 3 lớp. So hệ thống, không kết luận kiến trúc vượt trội vì train khác nhau. Nguồn checkpoint DB overlap chưa rõ. Nếu còn thời gian: đối chứng fine-tune RDD-only cùng init/step, 3 vs 10 lớp cùng nguồn, hoặc sampling/ECA; không bắt buộc.
Báo cáo mAP50, mAP50-95 (101-point), Precision/Recall/F1 tại ngưỡng khóa Val, FPPI tại cùng recall (nếu không đạt ghi N/A), per-class recall, FPS cùng thiết bị batch1. Đề xuất mục tiêu FPPI giảm >=10% tại cùng recall, mỗi lớp recall không giảm quá 2pp, ưu tiên mAP tăng. Đếm confuser FP theo GT không match class đúng IoU>=0.5, sau đó overlap với nhãn confuser (IoA pred>=.5, IoU target<.1 là quy tắc bảo thủ, công khai). Không đồng nhất số box bị lọc với FP. Chốt protocol trước test; không chọn theo test. So thêm R50/R55/R60 nếu đạt. Tất cả TTA parameters chọn trên Val.

## TTA + WBF
- Chạy cùng trọng số trên ảnh gốc 640, lật ngang 640, có thể thêm ảnh 960 nếu tốc độ đủ. YOLO26 end-to-end có thể không hỗ trợ augment=True; tự transform và đảo tọa độ.
- WBF ghép theo class và IoU (ứng viên .55), lấy tọa độ weighted confidence, score có phạt thiếu view; không cho box duplicate cùng view giả consensus. Nên thử 2-view trước. Không bảo đảm giảm FP nếu cả view đều sai, có thể mất TP nhỏ. Có thể bật chế độ ảnh tĩnh chính xác, webcam nhanh mặc định. Chỉ giữ nếu Val cải thiện, đo latency.
- Paper WBF: Solovyev et al. Image and Vision Computing 2021 https://doi.org/10.1016/j.imavis.2021.104117 . Code tham khảo https://github.com/ZFTurbo/Weighted-Boxes-Fusion .
- Script tta_wbf.py là ứng viên minh họa inference, chưa kiểm thử YOLO thực. Không thay frozen LE-FPR.
## App và báo cáo
Cập nhật map class tiếng Việt, toggle hiển thị lớp hỗ trợ, A/B cũ vs mới trên cùng ảnh/frame (không phải chung một lượt YOLO như LE-FPR vì weights khác). TTA toggle. Có GT mới được đánh giá TP/FP/FN. Đo end-to-end, không lấy model-only làm FPS app. Báo cáo 10 phút: dataset/label mapping, phương pháp training + TTA nếu đạt, benchmark/limitations, demo. Không đưa hàng loạt version thất bại vào báo cáo chính.
