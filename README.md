# Phát hiện hư hỏng mặt đường — RDD
Bàn giao ngày 10/12/2026. Mục tiêu: đồ án ứng dụng, cải thiện độ chính xác và giảm nhận diện nhầm vết vá/vùng nước; ưu tiên YOLO26s nguyên bản và dữ liệu có nhãn sẵn, không làm phức tạp kiến trúc.

## Bắt đầu
- [Bàn giao tổng thể](docs/HANDOVER.md): kết quả đã có, hướng phát triển, tiêu chí đánh giá.
- [Hướng dẫn Jupyter](docs/JUPYTER.md): đường dẫn, tải tiếp ZIP, môi trường, training, resume.
- [Kế hoạch PaveTrack](docs/NEXT.md): ánh xạ lớp, chia dữ liệu, TTA/WBF ứng viên.
- [Mã hỗ trợ tiếp tục](scripts/): tải tiếp, kiểm tra ZIP và kiểm kê, huấn luyện khi dữ liệu đã chuẩn bị, thử WBF.
- [Tài liệu phiên bản cũ](archive/): báo cáo, V2 training config, hash và danh mục backup.
- [Mã nguồn lịch sử nguyên bản](legacy/): 217 tệp text từ 12 gói ZIP V3–V4.6, app và ECA/HNM; 26 tệp gốc V2 nằm trong archive/V2. Tổng 243 tệp khớp Git blob hash, xem [SOURCE_INDEX](archive/SOURCE_INDEX.json).
- [Kiểm thử công cụ chuẩn bị mới](docs/PREPARE_SELFTEST.md) và [cấu hình mapping mẫu](configs/pavetrack_mapping.example.json).

**Trạng thái hiện tại:** A0 và LE-FPR đã có kết quả lịch sử; app A/B đã thử cache, chưa nghiệm thu live. PaveTrack tải dở 2,5 GiB/28,14 GiB tại vault; chưa train mô hình kết hợp. Không coi kết quả cũ là kết quả mới. TTA/WBF chưa chứng minh hiệu quả trên dữ liệu này.

Không commit dataset, trọng số, cache, venv, thông tin xác thực hoặc link tải có token. Dữ liệu và checkpoint lớn lưu ngoài Git, tại vault hoặc bản sao cục bộ. Repo công khai: kiểm tra quyền phân phối trước khi đưa thêm tài sản bên thứ ba. Các tài liệu lịch sử dùng tên CA-FPR/LE-FPR cho cùng phương pháp cuối V4.6. 

[Bản sao dữ liệu và trọng số ngoài GitHub](docs/BACKUP.md) · [Kết quả tự kiểm tra mã chuẩn bị](docs/PREPARE_SELFTEST.md).
