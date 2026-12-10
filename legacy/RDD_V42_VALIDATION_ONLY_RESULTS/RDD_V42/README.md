# RDD V4.2 — Validation-only development

No server use. All 6 detectors use the same 16 prediction-only features and 27 candidates (raw + 26). Fit, Selection and Calibration are pHash-grouped partitions of historical RDD validation. Fit supplies all learned score offsets. No Test evaluation program is included. The historical combined manifest is filtered to validation records during staging; only validation prediction members are copied. No external dataset is used in this round, including SVRDD development regions, since the shared member also includes the historical Xicheng evaluation rows.

## Reproduce locally (not on rented server)

Install requirements in an isolated local Python environment. Actual versions are recorded in `versions.json`. The V2 filename can vary, but file bytes must match the cache index SHA-256. Only load trusted joblib files.

```
python selftest.py
python prepare_dev.py --v2 "RDD26S_V2_FINAL_RESULTS.zip" --cache RDD_V4_CACHE.zip --out dev_only
python develop.py --dev dev_only --out development_results
```

Keep full source archives separate from the development runtime. `prepare_dev.py` is the only source-archive reader. The development command accepts only the staged directory. No external/test command is exposed. `collect.py` aggregates separate completed model runs and audits all six; for a single full run use `--parts development_results`. Actual run was parallelized by model; original sequential worker stopped after A0 and DB_yolo26s completed to avoid duplicate computation. All six completed results are in `V42_RESULTS`. No training of YOLO weights. Ranker artifacts are provisional, not frozen/deployment approved.

Selection criterion: choose strongest guarded improvement at R55, report Calibration for that candidate only. Gate: >=20% reduction on both Selection and Calibration, secondary R50 nonnegative, per-class recall loss <=2pp, mAP50 loss <=2pp, mAP50-95 loss <=1pp, A0 better than all optimized comparators. No automatic Test even when gate passes. No separate simple class-only calibration comparator in this round; score anchoring is used consistently for learned candidates. No confuser-specific visual model because RDD metadata lacks confuser labels and visual features. Training labels derived from existing annotations; unlabeled images excluded from fit negatives. DetectionBench training overlap unresolved; comparisons exploratory. Historical validation has been reused; future rounds must remain development only until method is frozen. Actual inference/FPS, independent confirmation and external generalization not tested.
