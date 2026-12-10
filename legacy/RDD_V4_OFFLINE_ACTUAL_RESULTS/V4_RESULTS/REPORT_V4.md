# V4 Offline — actual cache experiment

Scope: 24 validated cache members, six detectors, 12 completed RDD/SVRDD lanes, zero lane errors. All experiments use historical predictions, no new detector inference or server time. WaterFilled cache validated but not used for method selection or new benchmarking.

## Selected configurations and evaluation

| Dataset | Model | Selected | Raw FPPI | Selected FPPI | Relative FP reduction |
|---|---|---|---:|---:|---:|
| RDD | A0 | raw | 0.38694 | 0.38694 | 0.00% |
| SVRDD | A0 | confuser_visual_0.5 | 0.12727 | 0.09495 | 25.40% |
| RDD | DB_yolo26s | error_rank_0.5 | 0.44130 | 0.35481 | 19.60% |
| SVRDD | DB_yolo26s | confuser_meta_0.5 | 0.13535 | 0.09798 | 27.61% |
| RDD | DB_yolo26m | error_rank_0.5 | 0.43123 | 0.35898 | 16.75% |
| SVRDD | DB_yolo26m | confuser_meta_0.5 | 0.16465 | 0.10707 | 34.97% |
| RDD | DB_yolov8s | error_rank_0.5 | 0.43470 | 0.32876 | 24.37% |
| SVRDD | DB_yolov8s | confuser_meta_0.5 | 0.14848 | 0.10505 | 29.25% |
| RDD | M0 | raw | 0.40778 | 0.40778 | 0.00% |
| SVRDD | M0 | box_1.0 | 0.12121 | 0.10707 | 11.67% |
| RDD | M1 | box_rank_0.5 | 0.38781 | 0.35620 | 8.15% |
| SVRDD | M1 | box_1.0 | 0.12525 | 0.11010 | 12.10% |

RDD evaluation is at recall 55%, SVRDD Xicheng at recall 20% (first reachable threshold at or above target). RDD A0 did not meet the 10% selection criterion and retains raw predictions. Other detectors benefit more from the metadata ranking method; the previous A0 advantage does not survive comparable postprocessing.

SVRDD A0 visual method: 126 to 94 FP, 229 TP unchanged, 25.40% relative FP reduction; mAP50 24.97% to 26.02%, mAP50-95 11.01% to 11.23%. D00-specific FP at recall 20.1%: 67 to 64. Most overall improvement was D10 and D40; no correct D40 detections at the chosen operating point. The A0 visual branch has more input features than comparator branches, so an architecture-superiority claim is not supported. At individually locked thresholds, A0 visual FPPI 0.08788, recall 19.49%, vs raw 0.10303 and 18.01%. Cluster bootstrap difference FPPI CI95 [-0.02831,-0.00202]; recall difference CI95 [0.00587,0.02371]. These are locked threshold differences, not matched-recall confidence intervals. All evaluation is retrospective; SVRDD previously observed and DetectionBench training overlap unresolved.

## Deployment
A0 visual rank.joblib + inference_config.json are in SVRDD/A0. Original A0 weight not duplicated. The visual descriptor is copied verbatim from V3.1 run.py. The local entrypoint infer_image.py uses the original prediction settings; class mapping and weight hash are checked. Cached postprocessor reproduced expected outputs on 30 real cached images; visual descriptor shape verified on synthetic image. Actual image inference and FPS have not been tested. The SVRDD config is domain-specific, not a universal detector. RDD configuration retains raw A0. Only load trusted joblib artifacts.

## Reproducibility
Optimized matching skips impossible candidates; vectorized box correction preserves algorithm. Synthetic selftest passed. Actual cache hash and all member hashes/row identity verified. See diagnostics for D00 error taxonomy and patch overlap. No image pixels in cache, so weak negative labels cannot be visually verified here.
