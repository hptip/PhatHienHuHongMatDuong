# V4.3 reproducibility
Use Python with numpy, scipy, scikit-learn, joblib. From this code directory:
```
python prepare.py --v2 /path/to/RDD26S_V2_FINAL_RESULTS.zip --cache /path/to/RDD_V4_CACHE.zip --out ../dev
python selftest.py
python develop.py --dev ../dev --out ../results --model A0
python develop.py --dev ../dev --out ../results --model A0 --visual
```
Repeat metadata command for DB_yolo26s DB_yolo26m DB_yolov8s M0 M1. The input development folder contains allowed regions only. Do not use the held-out test for tuning. A0 visual uses extra cached descriptors, not comparable to metadata-only baselines as a controlled feature comparison. Only load trusted joblib artifacts. No detector inference or final test script included. The source file V2 must exactly match the cache hash.
