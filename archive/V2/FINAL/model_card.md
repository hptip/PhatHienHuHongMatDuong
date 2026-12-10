# YOLO26s-RDD V2

Selected: A0

Status: PARTIAL_NOT_FINAL

V2 kế thừa M1 và dùng đối chứng A0 cùng lượt ảnh; A1 thay trọng số box-distance loss, A2 crop đối tượng, A3 kết hợp. CNR là nhánh bổ sung có điều kiện. Lựa chọn chỉ theo Validation. Không so sánh DetectionBench trên RDD_test do split đã đổi. Kết quả Test V1 đã quan sát nên chỉ dùng so sánh lịch sử. Các ngưỡng đã khóa trước khi kiểm thử cuối. CNR, dữ liệu âm và confidence không tự chứng minh giảm nhầm vũng nước nếu thiếu nhãn phù hợp. Số liệu AP/P/R/F1 ở thang 0–1. Một seed, bootstrap theo nhóm pHash cho P/R/F1/FP không thay thế lặp seed. Các kết quả thiếu không được điền giả.

RDD2022: https://doi.org/10.1002/gdj3.260; DetectionBench: https://github.com/dronefreak/DetectionBench; YOLO26: https://docs.ultralytics.com/models/yolo26/; loss: https://docs.ultralytics.com/usage/cfg/; SVRDD: https://doi.org/10.1038/s41597-024-03263-7; IRRDD: https://doi.org/10.1049/ipr2.12940; WaterFilled: https://doi.org/10.17632/tp95cdvgm8.1; PaveTrack: https://doi.org/10.1038/s41597-025-05748-5; PaveSeg: https://doi.org/10.1371/journal.pone.0335745.
