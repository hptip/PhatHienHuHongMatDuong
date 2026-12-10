# RDD – CA-FPR frozen V4.6 (stages 3 and 4)
Final candidate: A0 YOLO26s-RDD plus learned box refinement (4 LightGBM regressors) and error-aware ranking (hard-example binary classifier + localization-quality regressor), with class score offsets. The saved training bundle also contains the unselected LambdaRank candidate; its output is not used in final scores. The final method uses prediction metadata, not pixels or explicit confuser annotations. CA-FPR is the working project name, not a claim of a novel YOLO architecture.

## Contents
- `frozen/best.pt`: actual original A0 weight from V2; `model.joblib`: selected postprocessor; `config.json`: configuration and hashes. Both weights and postprocessor are required. `best.pt` alone is not the improved system.
- `results/validation.json`: validation gate and ablation. `*_final.json`: held configuration evaluation, per-image counts, class AP, fixed threshold and matched-recall metrics. `benchmark.csv`, `ablation.csv`, `REPORT.md`: reporting files. `selftest_final.log`: 60-image cache parity.
- `code/`: reproducible validation preparation, phase3/phase4, postprocessor and single-image example. `prior/`: previous saved candidate weights and validation summaries for phase3. Only load trusted pickle/joblib/PT artifacts.

## Reproduce (CPU, no rented server, requires original cache and V2 ZIP)
Tested with Python 3.13.5 and requirements.txt. In shell or PowerShell, from the extracted directory:
```
python -m pip install -r requirements.txt
python code/prepare_dev.py --v2 "RDD26S_V2_FINAL_RESULTS(1).zip" --cache RDD_V4_CACHE.zip --out dev_only
python code/phase3.py dev_only prior
python code/phase4.py "RDD26S_V2_FINAL_RESULTS(1).zip" RDD_V4_CACHE.zip A0
python code/phase4.py "RDD26S_V2_FINAL_RESULTS(1).zip" RDD_V4_CACHE.zip DB_yolo26s
python code/phase4.py "RDD26S_V2_FINAL_RESULTS(1).zip" RDD_V4_CACHE.zip DB_yolov8s
python code/phase4.py "RDD26S_V2_FINAL_RESULTS(1).zip" RDD_V4_CACHE.zip DB_yolo26m
python code/selftest_final.py dev_only
```
Supply the actual absolute paths if ZIPs are elsewhere. Re-running phase3 overwrites config/results; use a separate extracted copy for reproduction. Do not rerun model selection after reading test scores. Historical test/validation use is disclosed; this is not a new independent blind test. The raw baseline checkpoints may have trained on different splits; no claim of equal-training architecture superiority. RF-DETR lacks corresponding cached predictions, so excluded. No new GPU inference, timing or application acceptance performed.

## Inference example
Install the original compatible Ultralytics/PyTorch/OpenCV environment in addition to the requirements. A real image was not tested here; the cached-box parity test passed. On original weights:
```
python code/infer_image.py --image example.jpg --out output.jpg --device cpu
```
Uses imgsz=640, conf=.001, iou=.7, max_det=300, FP32, then frozen postprocessing at threshold 0.2790414772816785. Never prefilter at .25 before postprocessing. The same parameters apply to video/webcam per frame; performance has not yet been measured. Python API `Postprocessor` expects native pixel boxes [x1,y1,x2,y2,score,class], class order D00,D10,D20,D40, and original image dimensions. No GT needed. For no predictions returns an empty 0x6 array.
