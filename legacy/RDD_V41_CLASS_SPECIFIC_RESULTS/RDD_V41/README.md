# RDD V4.1: class-specific confuser-aware ranking and score anchoring
Offline cache-based study. No server or detector training required.
Run:
```
python class_specific.py --v2 "RDD26S_V2_FINAL_RESULTS.zip" --cache RDD_V4_CACHE.zip --out V41_ANCHORED_RESULTS --models A0 DB_yolo26s DB_yolov8s DB_yolo26m M0 M1
```
Use a compatible Python/scikit-learn environment. The V2 ZIP must match the cache's SHA-256.
For image inference, install a compatible Ultralytics/PyTorch/OpenCV environment and use the original matching weights:
```
python infer_image_v41.py --weights best.pt --config ../V41_ANCHORED_RESULTS/RDD/A0/deploy.json --image example.jpg --out result.jpg
```
The SVRDD config additionally needs the exact 78-D handcrafted visual descriptors from V3.1. The script computes them from the BGR image. Only load trusted joblib files. Live image inference not yet tested; deployment score parity checked on cached boxes.
The initial unanchored experiment is provided as class_specific_initial.py and initial_results. The anchored variant was designed after inspecting Selection performance; no new independent test is available. All results are retrospective; selection and calibration are separate, historical test results were previously observed. DB training overlap and feature asymmetry remain. No FPS or cross-domain deployment claims.
