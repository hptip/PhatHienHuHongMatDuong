# RDD V4 — Offline error-aware FPR (8-token budget)

## Goal and scope
No YOLO retraining, no GPU/CPU inference on the rented server. Export existing verified V3.1 cache once, then run experiments on a local computer (or return the cache for offline analysis). CPU and GPU time on the rental cost the same. All historical RDD/SVRDD evaluations are exploratory; DetectionBench train/test overlap remains unresolved. No new independent dataset or guaranteed improvement.

## Server (only when ready to export)
Place this directory in ~/vault/RDD_V4_OFFLINE. Existing server V2 name is RDD26S_V2_FINAL_RESULTS.zip. No venv or package installs required for export, only Python 3.11 (standard library).

```bash
cd ~/vault/RDD_V4_OFFLINE
ROOT="$HOME/vault/RoadDamageDetection"
V2="$HOME/vault/RDD26S_V2_FINAL_RESULTS.zip"
python export_cache.py --root "$ROOT" --v2 "$V2" --out "$HOME/vault/RDD_V4_CACHE.zip" --minutes 12
```

Export validates model+manifest identity from the original V3.1 source, image IDs/order, ground truth and row count; partial files are skipped, never used as complete files. It includes raw predictions for all six YOLO models (A0 and external YOLOs first), and 78-D cached visual features for A0/SVRDD only. WaterFilled is exported for future analysis; no WaterFilled experiment in this release. The output contains index.json with missing files and content hashes. 12 minutes is a soft export budget; compressing a completed member may take additional time. No automatic shutdown. Download ZIP, verify file size/integrity and stop server. Do not run launch.sh from V3/V3.1 again. Do not install packages or run offline.py on rental. If only A0 and DB_yolo26s are needed, use --only-core initially; if feature verification fails, use --no-features and a different output name. No automatic inference fallback. If cache is missing, retain remaining token and report the index/errors.

## Offline (local PC)
Copy RDD_V4_CACHE.zip, this code folder and the original V2 result archive to your computer. The V2 archive must match the hash recorded in the cache (name can differ). Python 3.11+ recommended. PowerShell example:

```powershell
cd RDD_V4_OFFLINE
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe selftest.py
.\.venv\Scripts\python.exe offline.py --v2 "..\RDD26S_V2_FINAL_RESULTS.zip" --cache "..\RDD_V4_CACHE.zip" --out "..\V4_RESULTS"
```

Use --models A0 DB_yolo26s for a smaller local run. Local fitting time is not rental time. No downloads or detector inference inside offline.py. Can return RDD_V4_CACHE.zip to ChatGPT instead of running locally.

## Experiment design
- RDD: split original Validation by pHash/SHA components into ~60% fit, ~20% method selection, ~20% threshold calibration. RDD Test is historical evaluation only. Fit robust box geometry corrections conditioned on class and aspect ratio, one-to-one error-aware score ranking, class calibration; compare individual and combined configurations. Select only >=10% FPPI improvement at R55 with <=2pp per-class recall loss, <=2pp AP50 loss and <=1pp AP50-95 loss on selection. Otherwise use raw A0. Evaluate at R50/R55 and report D00-specific R45/R50. AP uses 101-point interpolation and explicit score ties; may differ slightly from V3.1.
- SVRDD: geographic partition (Chaoyang + Fengtai fit, Haidian selection, Dongcheng threshold calibration, Xicheng held-out retrospective evaluation). Drop near-duplicate groups spanning partitions. Fit the same metadata confuser ranker for all available YOLOs, plus A0-only cached visual-feature ablation. Positive = one-to-one match IoU>=.5; negative = unmatched prediction with >=.5 intersection/prediction area with labelled patch/manhole and <.1 overlap IoU with any target damage. These are weak labels, not verified true negatives. Report R10/R20; separate configuration from RDD, not a universal detector. SVRDD was previously observed; geographic holdout is retrospective, not a new independent test. No 7-class YOLO training under current budget.
- Taxonomy: duplicate, wrong_class, localization (same-class IoU .1–.5), mixed_low_iou, background_or_unlabeled. FP counts match one-to-one evaluation at locked threshold. Confuser overlap is not proof of a false alarm by itself. D00 review IDs and boxes are saved for future image review. Cluster bootstrap of fixed-threshold differences uses pHash grouping, not training-seed uncertainty or a matched-recall test.
- Comparison: each available baseline gets same metadata-only menu; A0 visual features are an extra exploratory branch, not a fair equal-feature architecture comparison. No independent performance claim. Selected method can fail on historical evaluation; do not retune on Test or promote based on Test.

## Outputs
summary.json, comparison.csv, per model/domain splits.json, selection.json, results.json (AP, matched recall, fixed threshold, taxonomy, bootstrap), inference_config.json and rank.joblib if selected. See errors in summary if incomplete. Keep original V2 A0 weight. postprocess.py loads selected metadata-only/geometry config; inputs detector predictions at the original score floor .001, xyxy in original pixel coordinates, mapped classes 0..3. Optional weight file verification. Visual branch requires the identical 78-D V3 feature extraction per candidate (see original V31 run.py); no full visual integration or FPS verification. Do not use SVRDD-specific config as universal deployment. Only load joblib files you generated and trust.

## Validation status
Synthetic tests cover cache export and validation, both fitting lanes, one-to-one matching, score ties, class recall, confuser taxonomy, pHash grouping, box correction, no-prediction input, and metadata postprocessor. Actual cache remains on user's server, unavailable here; no live inference, no actual dataset training, no live deployment or speed measurement. The tool is ready for user-side export; results are not claimed until real cache is supplied.
