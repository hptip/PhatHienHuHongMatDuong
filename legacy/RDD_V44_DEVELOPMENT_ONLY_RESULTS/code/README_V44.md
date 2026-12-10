# V4.4 Class-balanced development-only study
Requires Python, NumPy, SciPy, scikit-learn, joblib. Use the physically filtered V4.3 development directory (6913 rows per model, with records.json, audit.json and V4.3 protocol.json). No test archive input is accepted by v44.py. If the directory is unavailable, the original V4.3 prepare.py creates it; that preparatory script streams the SVRDD member and skips held-out rows before decoding. It is not necessary for reruns using an existing development folder.

```
python selftest_v44.py
python v44.py --dev /path/to/V43_work/dev --out ../results --model A0
python v44.py --dev /path/to/V43_work/dev --out ../results --model A0 --visual
python d40_bound.py --dev /path/to/V43_work/dev --out ../results/d40_upper_bound.json
```
Repeat metadata run for DB_yolo26s DB_yolo26m DB_yolov8s M0 M1. See protocol_v44.json for pre-run selection rules. A0-only visual ablation is not an equal-feature detector comparison. All models use frozen historical predictions. No model qualified; no final config is promoted. Calibration has been historically observed and is not blind. Class points are matched recall diagnostics, not fixed operating-point independent evaluation. No Test/FPS/live inference. Only load trusted joblib artifacts.
