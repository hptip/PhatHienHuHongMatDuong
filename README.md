# Phát hiện hư hỏng mặt đường — RDD

**[Đọc bản bàn giao sau M3_Safe](docs/HANDOFF_M3.md)** trước khi tiếp tục huấn luyện hoặc viết báo cáo. Tài liệu ghi lại cấu hình đã kiểm chứng, các thông số M3 cần đối chiếu trên Jupyter, kết quả đánh giá và cách thu thập log.

Đã hoàn thành M1, M2 và M3_Safe trên dữ liệu kết hợp RDD2022 và PaveTrack China. Mô hình phát hiện ba lớp gồm vết nứt, nứt da cá sấu và ổ gà. Hai chế độ dùng chung trọng số M3_Safe.

| Chế độ | Suy luận | mAP50 trên Combined Test | mAP50–95 |
|---|---|---:|---:|
| Fast | 640 px | 44,66% | 22,79% |
| Accurate | 800 px và TTA lật ngang | 49,88% | 24,85% |

## Tài liệu các giai đoạn trước

[Kế hoạch HNM](docs/HNM_PLAN.md) mô tả thử nghiệm M1 và M2 trước khi chuyển sang M3_Safe. Các hướng dẫn dưới đây có thể phản ánh trạng thái cũ của server.

- [Bàn giao tổng thể](docs/HANDOVER.md): kết quả đã có, hướng phát triển, tiêu chí đánh giá.
- [Hướng dẫn Jupyter](docs/JUPYTER.md): đường dẫn, tải tiếp ZIP, môi trường, training, resume.
- [Kế hoạch HNM trước M3](docs/NEXT.md): hướng HNM, thứ tự thực hiện.
- [Mã hỗ trợ tiếp tục](scripts/): tải tiếp, kiểm tra ZIP và kiểm kê, helper chuẩn bị và training cũ; chưa có HNM sampler.
- [Tài liệu phiên bản cũ](archive/): báo cáo, V2 training config, hash và danh mục backup.
- [Mã nguồn lịch sử nguyên bản](legacy/): 217 tệp text từ 12 gói ZIP V3–V4.6, app và ECA/HNM; 26 tệp gốc V2 nằm trong archive/V2. Tổng 243 tệp khớp Git blob hash, xem [SOURCE_INDEX](archive/SOURCE_INDEX.json).
- [Kiểm thử công cụ chuẩn bị mới](docs/PREPARE_SELFTEST.md) và [cấu hình mapping mẫu](configs/pavetrack_mapping.example.json).

## Lưu trữ

Không commit dataset, trọng số, cache, venv, thông tin xác thực hoặc link tải có token. Dữ liệu và checkpoint lớn lưu ngoài Git, tại vault hoặc bản sao cục bộ. Repo công khai: kiểm tra quyền phân phối trước khi đưa thêm tài sản bên thứ ba. Các tài liệu lịch sử dùng tên CA-FPR/LE-FPR cho cùng phương pháp cuối V4.6. 

[Bản sao dữ liệu và trọng số ngoài GitHub](docs/BACKUP.md) · [Kết quả tự kiểm tra mã chuẩn bị](docs/PREPARE_SELFTEST.md).
