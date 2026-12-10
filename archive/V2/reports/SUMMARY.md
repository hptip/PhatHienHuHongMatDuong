# YOLO26s-RDD V2

Trạng thái: PARTIAL_NOT_FINAL
Mô hình: A0

V2 kế thừa M1 và dùng đối chứng A0 cùng lượt ảnh; A1 thay trọng số box-distance loss, A2 crop đối tượng, A3 kết hợp. CNR là nhánh bổ sung có điều kiện. Lựa chọn chỉ theo Validation. Không so sánh DetectionBench trên RDD_test do split đã đổi. Kết quả Test V1 đã quan sát nên chỉ dùng so sánh lịch sử. Các ngưỡng đã khóa trước khi kiểm thử cuối. CNR, dữ liệu âm và confidence không tự chứng minh giảm nhầm vũng nước nếu thiếu nhãn phù hợp. Số liệu AP/P/R/F1 ở thang 0–1. Một seed, bootstrap theo nhóm pHash cho P/R/F1/FP không thay thế lặp seed. Các kết quả thiếu không được điền giả.

```json
{
  "status": "PARTIAL_NOT_FINAL",
  "selected": "A0",
  "reason": "validation-only vs equal-step A0 and M1; no forced improvement",
  "A_complete": true,
  "CNR_complete": false,
  "fresh_external_evaluated": [
    "WaterFilled"
  ],
  "missing_domains": [
    "IRRDD",
    "Indonesia",
    "PaveTrackTest"
  ],
  "missing_comparison_pairs": [
    [
      "WaterFilled",
      "DB_rfdetr-small"
    ]
  ],
  "unfinished_or_failed": [
    {
      "stage": "ext:Indonesia",
      "state": "FAILED",
      "started": "2026-12-08 17:12:13",
      "seconds": 0.16664983797818422,
      "error": "exit 1; see launcher.log"
    },
    {
      "stage": "ext:IRRDD",
      "state": "FAILED",
      "started": "2026-12-08 17:12:13",
      "seconds": 26.01109970267862,
      "error": "exit 1; see launcher.log"
    },
    {
      "stage": "ext:PaveTrackTest",
      "state": "FAILED",
      "started": "2026-12-08 17:12:39",
      "seconds": 0.11700641317293048,
      "error": "exit 1; see launcher.log"
    },
    {
      "stage": "cnr",
      "state": "SKIPPED",
      "reason": "PaveTrack train/dev missing, incomplete A or insufficient paired budget"
    },
    {
      "stage": "eval:DB_rfdetr-small:WaterFilled",
      "state": "FAILED",
      "started": "2026-12-08 20:20:54",
      "seconds": 10.832406351808459,
      "error": "exit 1; see launcher.log"
    }
  ],
  "note": "V1 RDD_test/SVRDD/PaveSegJoint are historical/exploratory. Only previously unevaluated external datasets are candidate confirmation; provenance/pretraining unknown. One seed. No guarantee improvement. AP is score-ranked, P/R/F1 fixed .25 or tuned. CNR with additional source is separately identified. Puddle and wet-pothole evidence depends on annotations. Report not a peer-reviewed conclusion."
}
```

RDD2022: https://doi.org/10.1002/gdj3.260; DetectionBench: https://github.com/dronefreak/DetectionBench; YOLO26: https://docs.ultralytics.com/models/yolo26/; loss: https://docs.ultralytics.com/usage/cfg/; SVRDD: https://doi.org/10.1038/s41597-024-03263-7; IRRDD: https://doi.org/10.1049/ipr2.12940; WaterFilled: https://doi.org/10.17632/tp95cdvgm8.1; PaveTrack: https://doi.org/10.1038/s41597-025-05748-5; PaveSeg: https://doi.org/10.1371/journal.pone.0335745.
