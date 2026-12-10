# V4 actual results and optional local inference
See V4_RESULTS/REPORT_V4.md and the original README.md. 
To reproduce: `python offline.py --v2 PATH_TO_V2_ZIP --cache PATH_TO_CACHE_ZIP --out PATH_TO_RESULTS`
Optional local inference (existing YOLO environment, cv2, sklearn, joblib):
`python infer_image.py --weights PATH_TO_A0.pt --config ../V4_RESULTS/SVRDD/A0/inference_config.json --image PATH_TO_IMAGE --out demo --device cpu`
For RDD use ../V4_RESULTS/RDD/A0/inference_config.json (raw). Do not use the SVRDD config as a generally validated deployment. Actual image inference not tested. No need to start rental server.
