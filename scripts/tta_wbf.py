"""Candidate TTA for a single image. Requires ensemble-boxes, numpy, opencv, ultralytics.
Not yet validated on live YOLO26 or PaveTrack. Output native pixels Nx6.
"""
import argparse,json
import numpy as np
def predict_tta(model,bgr,device="0",sizes=(640,640),flip=(False,True),iou_thr=.55,score_floor=.001,max_det=300):
    from ensemble_boxes import weighted_boxes_fusion
    if len(sizes)!=len(flip) or not sizes: raise ValueError("Need paired views")
    h,w=bgr.shape[:2];boxes=[];scores=[];labels=[]
    scale=np.array([w,h,w,h],dtype=float)
    for size,flipped in zip(sizes,flip):
        im=np.ascontiguousarray(bgr[:,::-1]) if flipped else bgr
        res=model.predict(im,imgsz=size,device=device,conf=score_floor,iou=.7,max_det=max_det,half=False,verbose=False)[0]
        b=res.boxes.xyxy.cpu().numpy().astype(float)
        s=res.boxes.conf.cpu().numpy().astype(float)
        c=res.boxes.cls.cpu().numpy().astype(int)
        if flipped and len(b): b[:,[0,2]]=w-b[:,[2,0]]
        b=np.clip(b/scale,0,1)
        valid=(b[:,2]>b[:,0])&(b[:,3]>b[:,1])
        # Standard WBF implementation: optional duplicate handling must be validated;
        # do not claim consensus is guaranteed or every suppressed box is FP.
        boxes.append(b[valid].tolist());scores.append(s[valid].tolist());labels.append(c[valid].tolist())
    if not any(boxes):return np.empty((0,6))
    b,s,c=weighted_boxes_fusion(boxes,scores,labels,weights=[1.]*len(sizes),iou_thr=iou_thr,
        skip_box_thr=score_floor,conf_type="box_and_model_avg")
    return np.column_stack([b*scale,s,c])
def main():
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--image",required=True)
    p.add_argument("--out",required=True);p.add_argument("--device",default="0");p.add_argument("--high-res",action="store_true")
    p.add_argument("--conf",type=float,default=.25);a=p.parse_args()
    import cv2
    from ultralytics import YOLO
    im=cv2.imread(a.image)
    if im is None:raise SystemExit("Unreadable image")
    model=YOLO(a.model)
    pred=predict_tta(model,im,a.device,(640,640,960) if a.high_res else (640,640),(False,True,False) if a.high_res else (False,True))
    with open(a.out,"w") as f:json.dump({"names":model.names,"raw_fused":pred.tolist(),"display":pred[pred[:,4]>=a.conf].tolist(),"confidence":a.conf},f,indent=2)
if __name__=="__main__":main()
