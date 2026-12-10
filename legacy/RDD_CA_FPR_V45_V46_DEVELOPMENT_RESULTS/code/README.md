# CA-FPR research V4.5 / V4.6 (development only)

Use the existing V42_work/dev_only directory produced from RDD validation cache, not the original all-split ZIP. It must contain protocol.json, records.json, lock.json, manifest.json and the matching model *_valid.jsonl files. No test evaluator included. Python with numpy, scipy, scikit-learn, lightgbm, joblib.

```
python selftest45.py
python run45.py --dev /path/to/dev_only --model A0 --out results
python run46.py --dev /path/to/dev_only --out results/A0_hard_quality
```

For identical V4.5 comparison rerun run45.py for DB_yolo26s, DB_yolo26m, DB_yolov8s, M0, M1. The V4.6 early screening only opens its Calibration evaluation if Selection passes the 20% gain threshold. All inputs are development data. These are experimental model artifacts, not frozen deployment weights. Only load trusted joblib artifacts. Code uses previous V42 evaluation implementation; not an Ultralytics official metric reproduction. See REPORT.md and gate.json.
