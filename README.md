# Phát hiện hư hỏng mặt đường — RDD
Cập nhật chiến lược ngày 11/12/2026. Mục tiêu: đồ án ứng dụng, cải thiện độ chính xác và giảm nhận diện nhầm vết vá/vùng nước; ưu tiên YOLO26s nguyên bản và dữ liệu có nhãn sẵn, không làm phức tạp kiến trúc.

## Chiến lược chính thức mới
**RDD2022 + PaveTrack China → 3 lớp → YOLO26s + Hard Negative Mining (HNM).** Giảm FP tại cùng Recall, không đổi kiến trúc/loss. Đối chứng HNM_M1 (đa nguồn, lấy mẫu thường) và HNM_M2 (đa nguồn, HNM), cùng init/steps. Xem [kế hoạch đầy đủ từ dataset đến benchmark](docs/HNM_PLAN.md). Đây là kế hoạch đã chốt, chưa triển khai code HNM mới hay train.

## Bắt đầu
- [Bàn giao tổng thể](docs/HANDOVER.md): kết quả đã có, hướng phát triển, tiêu chí đánh giá.
- [Hướng dẫn Jupyter](docs/JUPYTER.md): đường dẫn, tải tiếp ZIP, môi trường, training, resume.
- [Kế hoạch tiếp theo](docs/NEXT.md): hướng HNM, thứ tự thực hiện.
- [Mã hỗ trợ tiếp tục](scripts/): tải tiếp, kiểm tra ZIP và kiểm kê, helper chuẩn bị và training cũ; chưa có HNM sampler.
- [Tài liệu phiên bản cũ](archive/): báo cáo, V2 training config, hash và danh mục backup.
- [Mã nguồn lịch sử nguyên bản](legacy/): 217 tệp text từ 12 gói ZIP V3–V4.6, app và ECA/HNM; 26 tệp gốc V2 nằm trong archive/V2. Tổng 243 tệp khớp Git blob hash, xem [SOURCE_INDEX](archive/SOURCE_INDEX.json).
- [Kiểm thử công cụ chuẩn bị mới](docs/PREPARE_SELFTEST.md) và [cấu hình mapping mẫu](configs/pavetrack_mapping.example.json).

**Trạng thái hiện tại:** A0 và LE-FPR đã có kết quả lịch sử; app A/B đã thử cache, chưa nghiệm thu live. PaveTrack tải dở 2,5 GiB/28,14 GiB tại vault; chưa train mô hình kết hợp. Không coi kết quả cũ là kết quả mới. TTA/WBF không còn thuộc chiến lược chính; lưu để tham khảo lịch sử.

Không commit dataset, trọng số, cache, venv, thông tin xác thực hoặc link tải có token. Dữ liệu và checkpoint lớn lưu ngoài Git, tại vault hoặc bản sao cục bộ. Repo công khai: kiểm tra quyền phân phối trước khi đưa thêm tài sản bên thứ ba. Các tài liệu lịch sử dùng tên CA-FPR/LE-FPR cho cùng phương pháp cuối V4.6. 

[Bản sao dữ liệu và trọng số ngoài GitHub](docs/BACKUP.md) · [Kết quả tự kiểm tra mã chuẩn bị](docs/PREPARE_SELFTEST.md).
