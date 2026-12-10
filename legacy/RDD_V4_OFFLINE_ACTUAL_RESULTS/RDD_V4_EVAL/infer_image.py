"""Optional local image inference; not a new detector or a universal calibration."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from postprocess import Postprocessor
from visual_features import features

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights',required=True)
    ap.add_argument('--config',required=True)
    ap.add_argument('--image',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--device',default='cpu')
    a=ap.parse_args()
    pp=Postprocessor(a.config,a.weights)
    if pp.info['model']!='A0':
        raise ValueError('This entrypoint is restricted to the A0 checkpoint')
    if pp.info['lane']=='SVRDD':
        print('WARNING: SVRDD-specific retrospective configuration; not independently validated for other roads.')
    from ultralytics import YOLO
    im=cv2.imread(a.image)
    if im is None: raise ValueError('Cannot read image')
    model=YOLO(a.weights)
    names=model.names
    if [str(names[i]).upper() for i in range(4)]!=['D00','D10','D20','D40']:
        raise ValueError('Unexpected model class mapping')
    r=model.predict(im,imgsz=640,conf=.001,iou=.7,max_det=300,device=a.device,verbose=False)[0]
    p=np.column_stack([r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy(),r.boxes.cls.cpu().numpy()])
    ff=[features(im,b) for b in p] if pp.cfg.get('visual') else None
    selected=pp(p,im.shape[1],im.shape[0],ff)
    dest=Path(a.out); dest.mkdir(parents=True,exist_ok=True)
    (dest/'detections.json').write_text(json.dumps({'lane':pp.info['lane'],'method':pp.info['method'],'raw':p.tolist(),'filtered':selected.tolist()},indent=2))
    for b in selected:
        x,y,X,Y=map(int,b[:4]); cv2.rectangle(im,(x,y),(X,Y),(0,220,0),2)
        cv2.putText(im,f'{names[int(b[5])]} {b[4]:.3f}',(x,max(15,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,0),1)
    cv2.imwrite(str(dest/'annotated.jpg'),im)
if __name__=='__main__':main()
