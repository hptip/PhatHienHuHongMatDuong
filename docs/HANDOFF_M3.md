# Bàn giao YOLO26s sau M3_Safe • Phát hiện và phân loại hư hỏng mặt đường

## Đọc trước khi tiếp tục dự án
README của hptip/PhatHienHuHongMatDuong ngày 11/12/2026 mô tả kế hoạch trước khi train. Thực nghiệm đã đi qua M1, M2, M3_Safe, đánh giá nội bộ và benchmark ngoài. Không chạy lại pipeline HNM chỉ vì README ghi chưa train. Ưu tiên bằng chứng của đúng lượt chạy trên server, tiếp theo là báo cáo JSON, mã nguồn rồi mới đến đề xuất trong chat. Không ghi đè các lượt chạy cũ.

Sản phẩm dùng **một checkpoint M3_Safe với hai chế độ Fast và Accurate**. Tên cũ của Accurate là Accuracy. M1/M2 là đối chứng kỹ thuật để truy vết. Khi viết báo cáo chính chỉ giới thiệu Fast và Accurate theo yêu cầu hiện tại. Dùng tên kỹ thuật trong tài liệu bàn giao để tránh nhầm checkpoint.

## 1. Dữ liệu và môi trường

- Thư mục dự án trên Jupyter là ~/vault/RoadDamageDetection. Thư mục thực nghiệm là HNM bên trong dự án. Mã nguồn offline ở ~/vault/HNM_pipeline_offline_handoff. Môi trường research2026/auto_yolo26s_v1/venv dùng Python 3.11.13, PyTorch 2.9.1+cu128, Ultralytics 8.4.212, RTX PRO 6000 Blackwell.
- RDD2022 gộp D00 và D10 thành crack, D20 thành alligator crack, D40 thành pothole. PaveTrack China ánh xạ ID gốc 0, 4, 2 sang 0, 1, 2 tương ứng. Ảnh âm tính theo ba lớp có thể chứa vết vá hoặc vật thể khác.
- Loại 1.500 đường dẫn RDD lặp. Sửa 5.216 dòng PaveTrack bị dính nhãn theo quy tắc tách ID. Chưa xác minh thủ công toàn bộ. Từ 88.385 ứng viên giữ 87.821 sau kiểm tra trùng và xung đột, trong 564 ảnh loại có 8 ảnh thuộc 4 nhóm xung đột.
- Train 61.368 ảnh / 109.397 box, Val 13.196 / 23.670, Test 13.257 / 23.775. Tổng 156.842 box. SHA và pHash không chứng minh độc lập tuyến đường. Strict Val/Test là tập con PaveTrack theo tiền tố và ngày, 292/250 ảnh.
- Manifest HNM/dataset/combined_metadata/meta/manifest.jsonl, SHA256 81e325bb930702129862ac418c18d808e322a23b0cb295ff41584ff39e97dbf3. Dữ liệu làm việc /tmp/hnm_combined/data.yaml có thể mất khi tắt máy. Khi cần, chạy HNM/scripts/restore_dataset.py với Python của venv, kiểm tra lại đường dẫn và nhãn trước khi train. Giữ ZIP PaveTrack và ảnh RDD gốc.

## 2. Chiến lược huấn luyện đã đối chiếu

**M1 và M2.** Theo HNM_pipeline_offline_handoff_2026-12-14.zip, hnm/training.py, schedules.py, core.py và log, dùng chung khởi tạo 3 lớp từ YOLO26s pretrained COCO. A0 bốn lớp phục vụ mining. Khởi tạo chung có SHA256 bdd176cea07f25d66624c0e0a93a13375cc1cebbc930db3513dd7f8b3855dda7.

| Tham số M1/M2 | Giá trị |
|---|---|
| Epoch, kích thước, batch | 10, 640 px, 16 |
| Optimizer, lr0, seed | AdamW, 0.0001, 42 |
| AMP, deterministic, rect | True, True, False |
| workers, device | 0, 0 |
| mosaic, mixup, cutmix, copy_paste, close_mosaic | đều 0 |
| patience, save_period | 0, 1 |

Mỗi epoch phân tầng theo nguồn và tập lớp có trong ảnh, kể cả nhóm âm tính. Mỗi tầng lấy mẫu có hoàn lại với số lượt bằng số ảnh trong tầng, sau đó trộn. M1 dùng trọng số đều. M2 dùng trọng số mining trong [1,2]. Vì vậy số lượt giữ nguyên nhưng có thể lặp hoặc bỏ qua ảnh trong epoch. Không gán lịch này cho M3 khi chưa xác minh.

**Vì sao chuyển sang M3.** Tại recall xấp xỉ 60% trên Validation, M2 có 68.754 FP so với 65.448 của M1, tăng 5,05%. M2 giảm 288 FP trên nhóm dễ nhầm đã gán nhãn nhưng tăng 2.317 FP gần mục tiêu. M1 được chọn cho hướng cải thiện tổng thể. Đây là phép so sánh ở recall cố định, khác với bảng tối ưu F1 bên dưới.

**M3_Safe.** Hướng thiết kế là fine-tune từ M1 best.pt, giảm learning rate, dùng DataLoader thông thường và tăng cường ảnh nhẹ để giữ chi tiết vết nứt. Báo cáo cũ mô tả phương án 640 px, batch 16, AdamW, lr0 0.00005, tối đa 5 epoch, HSV nhẹ, xoay, dịch chuyển, scale và lật ngang, hạn chế Mosaic, tắt MixUp. **Đây là cấu hình dự kiến.** Chưa có args.yaml, results.csv và mã train của đúng lượt M3_Safe để chứng thực từng giá trị, nguồn khởi tạo, sampler và số epoch hoàn tất. Đề xuất M3 trước đó có batch 32 và lr0 0.0002. Log epoch 1/5 với 1.918 batch xuất hiện trước lệnh theo dõi M3_Safe. Không ghép hai lượt. Chưa có đối chứng cùng tổng số epoch để quy riêng mức tăng cho augmentation, optimizer hay thời gian train.

## 3. Kiểm chứng trước khi so sánh bên ngoài

Số liệu lấy từ report.json nội bộ có status COMPLETE và SHA manifest ở trên, evaluator hnm_post_auto.py. Dùng AP nội suy 101 điểm, mAP trung bình theo lớp. Khớp theo lớp một-một theo confidence, chọn ngưỡng tối đa micro-F1 trên Full Val ở IoU 0,50 rồi giữ cố định khi đánh giá Test. Không trộn với log Ultralytics hoặc AP micro của bước HNM.

### Full Validation • các chỉ số theo %

| Cấu hình | Ngưỡng | mAP50 | mAP50–95 | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|
| M1_640 | 0.173828125 | 41.95 | 21.11 | 49.18 | 37.52 | 42.56 |
| M2_640 | 0.158203125 | 40.81 | 20.75 | 47.61 | 38.20 | 42.39 |
| M3_Safe_640 | 0.187744140625 | 44.30 | 22.15 | 49.99 | 39.70 | 44.25 |
| M3_Safe_800 | 0.2139892578125 | 47.01 | 23.81 | 51.26 | 44.09 | 47.41 |
| M3_Safe_960 | 0.230224609375 | 45.96 | 22.65 | 50.06 | 44.90 | 47.34 |
| M3_Safe_800_flip | 0.226806640625 | 49.30 | 24.14 | 51.67 | 46.78 | 49.11 |
| M3_Safe_640_slice | 0.2783203125 | 40.34 | 19.34 | 42.51 | 46.55 | 44.44 |

### Combined Test • các chỉ số theo %

| Cấu hình | Ngưỡng | mAP50 | mAP50–95 | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|
| M1_640 | 0.173828125 | 41.76 | 21.22 | 49.44 | 37.38 | 42.57 |
| M2_640 | 0.158203125 | 41.19 | 20.96 | 47.53 | 37.94 | 42.20 |
| M3_Safe_640 | 0.187744140625 | 44.66 | 22.79 | 50.08 | 39.86 | 44.39 |
| M3_Safe_800_flip | 0.226806640625 | 49.88 | 24.85 | 51.76 | 46.65 | 49.07 |

Ở cùng 640 px trên Test, M3_Safe tăng khoảng 2,90 điểm mAP50 so với M1. Trên Validation cùng checkpoint, tăng từ 640 lên 800 px nâng mAP50 từ 44,30% lên 47,01%, thêm lật ngang đạt 49,30%. Đây là bằng chứng tách hiệu quả tăng độ phân giải và TTA trên Val. Không có dòng Test 800 px đơn lẻ để tách tương tự trên Test.

- Fast dùng M3_Safe_640. Accurate dùng M3_Safe_800_flip. TTA chạy ảnh gốc và bản lật ngang, đảo tọa độ rồi gộp bằng NMS theo lớp IoU 0,55. Cả hai dùng conf sàn 0,001 khi tính AP, max_det 300, half=True, rect=False, đối số iou=0,7. Không lấy số trên thanh trượt demo làm ngưỡng nội bộ.
- M1 tại HNM/runs/HNM_M1/weights/best.pt có SHA256 464cf8582a60fdf1a9b211209db41aa5100e1f041fe7b89cb11cbd9a027b4765.
- M3 tại HNM/runs/M3_Safe/weights/best.pt có SHA256 c9cbb7f76d65f945674b142f83749252d5d218646bbcf7aa8fbb8243eca8a07c.
- SVRDD dùng để đánh giá ngoài. Phân biệt bản cũ 500 Val + 2.000 Test với bản gộp 2.500 ảnh, 3.290 đối tượng. Dùng ngưỡng nội bộ ở bản gộp. Chỉ lấy số liệu từ tệp xác nhận đúng 2.500 ảnh. Không gọi cả tập là chưa từng quan sát. Giữ RTMDet-X ở cấu hình gốc khi trình bày. Không trộn FPS máy RTX 3050 với server.

## 4. Bổ sung bằng chứng M3 từ Jupyter

Chạy khối dưới trong Terminal khi có quyền truy cập server. Chỉ đọc nguồn và tạo một ZIP nhỏ mới, không train, không tải checkpoint lên. Xem lại tệp trước khi chia sẻ vì log có thể chứa đường dẫn riêng.

```bash
python - <<'PY'
from pathlib import Path
import hashlib, tempfile, zipfile, csv
v=Path.home()/'vault'
h=v/'RoadDamageDetection/HNM'
if not (h/'runs/M3_Safe').is_dir(): raise SystemExit('Không tìm thấy M3_Safe')
out=Path(tempfile.mkdtemp(prefix='M3_evidence_',dir=v))/'evidence.zip'
with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
    for name in ('HNM_M1','HNM_M2','M3_Safe'):
        run=h/'runs'/name
        for n in ('args.yaml','results.csv'):
            p=run/n
            if p.is_file(): z.write(p,p.relative_to(v))
            else: print('Thiếu',p)
        p=run/'results.csv'
        if p.is_file():
            with p.open() as f:
                rows=list(csv.reader(f))
                if len(rows)>1: print(name,'epoch cuối',rows[-1][0])
        p=run/'weights/best.pt'
        if p.is_file():
            with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
            z.writestr(name+'/best.sha256',digest)
            print(name,digest)
    for p in [h/'evaluation/m3_safe_selection.json',h/'logs/train_M3_Safe.log']:
        if p.is_file(): z.write(p,p.relative_to(v))
    for base in (h/'scripts',v/'HNM_pipeline_offline_handoff',h):
        if base.is_dir():
            for p in base.glob('*.py'):
                if 'm3' in p.name.lower() and str(p.relative_to(v)) not in z.namelist():
                    z.write(p,p.relative_to(v))
print(out)
PY
```

Đối chiếu model, data, optimizer, lr0, lrf, warmup, batch, imgsz, augmentation, freeze, seed, AMP, workers và epochs trong args.yaml. Dùng results.csv để xác định epoch thực chạy và diễn biến loss. Kiểm tra log, script và SHA để xác định checkpoint đầu vào, sampler tùy chỉnh và nguồn của best.pt. Nếu thiếu tệp, giữ trạng thái chưa xác minh. Khi muốn train thêm từ checkpoint đã hoàn thành, tạo run mới, giữ nguyên M3_Safe và phân biệt fine-tuning mới với resume một lần chạy bị ngắt.
