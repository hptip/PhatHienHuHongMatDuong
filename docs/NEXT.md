# Hướng phát triển hiện hành — 11/12/2026
Đã chốt [kế hoạch HNM đầy đủ](HNM_PLAN.md). Tài liệu này thay thế kế hoạch 9–10 lớp / TTA-WBF ngày 10/12, bản cũ lưu tại [archive](../archive/plans/NEXT_20261210.md).
- RDD2022 + PaveTrack China, ba lớp Crack, Alligator crack, Pothole; giữ ảnh confuser và nhãn gốc để đánh giá, không dùng làm lớp đầu ra.
- Mine FP nền bằng A0 trên TRAIN cả hai nguồn; không cần nhãn confuser; loại lỗi localization/duplicate/nhãn mơ hồ. Điểm tổng confidence, chuẩn hóa theo nguồn, weight 1–2.
- HNM_M1 và HNM_M2 cùng data, init 3 lớp và số update; chỉ khác sampling. Không sửa kiến trúc/loss, không TTA/LE-FPR.
- Chọn qua Val, khóa trước Test, so cùng Recall/FPPI, per-source và confuser. Không khẳng định HNM cải thiện nếu thiếu ablation.
- Ưu tiên viết code và kiểm thử offline, sau đó mới mở server. Tải tiếp ZIP, audit layout và mapping thật; không chạy các lệnh mcat cũ như pipeline HNM.
Trạng thái: kế hoạch đã chốt; chưa implement sampler, chưa kiểm dữ liệu PaveTrack thật, chưa train. Xem HNM_PLAN.md cho thông số, tiêu chí nghiệm thu, tài nguyên, checklist và blockers. Hướng dẫn môi trường/download tại JUPYTER.md.
