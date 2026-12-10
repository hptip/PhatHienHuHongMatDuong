# V4.2 — validation-only experiment

Gate: HOLD_DEVELOPMENT. Internal test and external test NOT_RUN. Six detectors, 27 configurations per detector (raw plus 26 candidates), same metadata and split IDs. No new detector inference or server use.

| Model | Selected | Selection FP raw → selected | Reduction | Calibration FP raw → selected | Reduction | Own gate |
|---|---|---:|---:|---:|---:|---|
| A0 | hybrid_0.5 | 481 → 435 | 9.56% | 397 → 354 | 10.83% | False |
| DB_yolo26s | specific_1.0 | 529 → 439 | 17.01% | 449 → 361 | 19.60% | False |
| DB_yolo26m | shared_1.0 | 553 → 429 | 22.42% | 446 → 331 | 25.78% | True |
| DB_yolov8s | shared_1.0 | 474 → 363 | 23.42% | 431 → 363 | 15.78% | False |
| M0 | shared_1.0 | 504 → 458 | 9.13% | 406 → 368 | 9.36% | False |
| M1 | shared_1.0 | 525 → 448 | 14.67% | 398 → 371 | 6.78% | False |

All points are at first reachable threshold at Recall >=55% (not deployment thresholds). Selection chooses the candidate; Calibration only assesses raw and selected. A0 fails the preregistered 20% requirement on both partitions and does not beat all optimized baselines. DB_yolo26m passes its own gate; no final evaluation is permitted in this round.

A0 selected Hybrid 0.5; D00 reduction at R45: 13.61% Selection and 10.53% Calibration. Calibration R50: 265 → 250 FP; R60: 586 → 536 FP. Selection mAP50 63.9472% → 64.9008%, mAP50-95 34.0822% → 34.2946%. Calibration mAP50 64.8846% → 65.7009%, mAP50-95 34.9847% → 35.0965%.

Limitations: historical validation; detector training overlap with DetectionBench unresolved. Same metadata features, not visual confuser features. Annotation-derived weak labels. No fresh images, no independent blind test, no inference/FPS, no bootstrap for confirmation. The mixed manifest was read only to filter validation records; the development directory contains six validation prediction files, not test/external data. No automatic final evaluation. See audit.json, protocol.json and per-model selection/calibration files.
