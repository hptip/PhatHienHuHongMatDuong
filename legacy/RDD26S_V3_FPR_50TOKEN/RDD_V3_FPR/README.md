# RDD26S V3-FPR — bản giới hạn 50 token
Mục tiêu: giảm FPPI tại Recall 0.55, không đánh đổi Recall hoặc AP quá mức. Dùng A0 đóng băng và bộ kiểm chứng gradient boosting với đặc trưng vùng ảnh, ngữ cảnh, màu, cạnh và hình học. Không fine-tune YOLO, không tải MobileNet, không tải dataset. Đối chứng geometry-only và A0 raw score. Mẫu âm khai thác từ train là weak labels, không phải đã duyệt thủ công; loại ảnh không nhãn và vùng IoU mơ hồ khỏi tập học âm. Không dùng validation/test để huấn luyện verifier.

## Cách chạy
Dùng đúng môi trường V2 (Python 3.11, torch CUDA, ultralytics 8.4.212, OpenCV, numpy). Kiểm tra `python -c "import ultralytics,torch,cv2,sklearn,joblib; print(torch.cuda.is_available())"`. Chỉ cài phần thiếu (`python -m pip install -r requirements-extra.txt` nếu sklearn/joblib thiếu). Không nâng cấp torch/ultralytics.

Upload ZIP V2 nguyên gốc và giải nén gói mã V3. Từ thư mục V3:
```
ROOT="$HOME/vault/RoadDamageDetection"
V2="$HOME/vault/RDD26S_V2_FINAL_RESULTS(1).zip"
python selftest.py
python run.py --v2 "$V2" --root "$ROOT" --out "$ROOT/research2026/V3_FPR_results" --preflight
bash launch.sh "$V2" "$ROOT"
```
Sửa đường dẫn V2 theo vị trí upload thật. Nếu storage server không còn, preflight báo thiếu ảnh/model; không chạy training cho đến khi khôi phục. Preflight quét checkpoint .pt bằng SHA-256 và spot-check ảnh, không tải dữ liệu. A0 được lấy từ ZIP và kiểm tra hash. Class mapping YOLO phải có D00/D10/D20/D40, nếu không dừng model đó để tránh mapping sai. Chỉ sử dụng checkpoint trùng hash V2. Cache JSONL lưu theo ảnh, chạy lại với cùng cấu hình có thể tái sử dụng dự đoán; nếu thay đổi đầu vào, dùng output mới. Cache không được đóng gói ZIP. Không xóa cache trước khi nghiệm thu. Launcher tự dừng process sau 215 phút, không tắt máy chủ: người dùng phải tắt server ngay khi có ZIP. Cài đặt/preflight/tải lên cũng tính token nếu server đang bật.

## Protocol
A0 được suy luận trên 6.000 ảnh train chọn ngẫu nhiên seed 42; toàn bộ validation 5.757 ảnh chọn alpha trong {0.5,1,2}. Geometry-only là ablation. Chỉ chọn context nếu FPPI@R55 giảm >=20% so với A0, AP50 giảm <=0.02 và AP50-95 giảm <=0.01. Không đạt: giữ A0. Không đổi ngưỡng sau test. Điểm số s * q^alpha. AP tính nội bộ 101-point, không phải COCOeval chính thức; dùng chung cho mọi model. FROC/FPPI tại cùng recall là phân tích đường cong trên từng tập (không phải ngưỡng deploy); ngưỡng deploy riêng lấy từ validation. Bootstrap cặp theo ảnh tại ngưỡng deploy cố định, không phải CI cho FPPI@matched recall; có tương quan ảnh/đường phố chưa mô hình hóa. WaterFilled chỉ đánh giá lớp D40; SVRDD dùng 4 lớp đích, lớp khác không tính GT; negative FAR là ảnh không có nhãn lớp đích, không đảm bảo thật sự không hư hỏng. RDD test, SVRDD, WaterFilled đều đã quan sát ở V2, không phải confirmatory holdout. DetectionBench split khác, so sánh nội bộ với checkpoint DB trên RDD test chỉ exploratory, có nguy cơ leakage (V2 lock ghi internal_comparators_eligible=false). Không tuyên bố thắng công bằng trên RDD nếu chưa xác minh provenance. So sánh chính xác cùng Recall trên SVRDD vẫn exploratory. RF-DETR và các nguồn mới chưa được hỗ trợ trong bản này. Không benchmark FPS và không có nhiều seed. Không cam kết giảm FP.

## Kết quả
`RDD26S_V3_FPR_RESULTS.zip` ở thư mục cha output, gồm checkpoint A0, verifier joblib, config inference (nếu được chọn), validation, benchmark, comparison.csv, REPORT.md, log, status. Nếu bị ngắt, chạy lại launcher với output cũ. Nếu hết token trước khi zip, lấy output nhỏ (không cần cache). Không xóa A0. Khi nghiệm thu, gửi ZIP lại để đánh giá.
