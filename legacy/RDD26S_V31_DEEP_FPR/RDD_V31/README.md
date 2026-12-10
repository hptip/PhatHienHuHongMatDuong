# V3.1 Deep-FPR
Frozen A0 and frozen ImageNet MobileNetV3-Small encoder; train four lightweight verification heads using weak TP/FP labels from Train only. Candidate selection on validation only. Twelve score fusion settings (four heads × three alpha). Metadata-only control includes confidence, class and geometry. No detector fine-tuning or HNM retraining. No RF-DETR adapter, no FPS measurement, no independent fresh test. DB internal RDD comparisons are exploratory because original training split may overlap. External annotations and weak labels may be incomplete. An unmatched box is not necessarily a real false alarm.

## Run
Activate the previously working environment:
```
cd ~/vault/RDD_V31
source ~/vault/RoadDamageDetection/research2026/auto_yolo26s_v1/venv/bin/activate
ROOT="$HOME/vault/RoadDamageDetection"
V2="$HOME/vault/RDD26S_V2_FINAL_RESULTS.zip"
python selftest.py
python -c 'import torch, ultralytics; from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights; assert torch.cuda.is_available(); mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT); print("READY")'
python run.py --v2 "$V2" --root "$ROOT" --out "$ROOT/research2026/V31_FPR_results" --preflight
bash launch.sh "$V2" "$ROOT"
```
Run the launcher only after successful checks. The pretrained encoder requires cached weights or access to the torchvision download server. Never silently substitute random weights. If the download fails, resolve it before full execution. Existing V3 prediction cache is copied and identity-checked; missing cache is recomputed. Deep features are not cached across executions. The default 170 minute soft budget and 180 minute watchdog apply to the launcher process, not the server billing session. Stop the server manually after download. If less than 36 tokens remain, shorten both limits before execution. Reserve extra time for setup and output. Results: `~/vault/RoadDamageDetection/research2026/RDD26S_V31_FPR_RESULTS.zip`.

## Tests
Local CPU synthetic tests cover metrics, matching, class mapping, crop encoder dimensions, head training and scoring. GPU, pretrained download and real dataset are not tested locally. Selection requires >=20% FPPI reduction at R55, better than metadata-only, and mAP50/mAP50-95 guardrails of 2/1 percentage points. If no candidate qualifies, retain A0. External domain fixed thresholds transferred from RDD validation; matched-recall metrics are retrospective curves, not deployment threshold selection.
