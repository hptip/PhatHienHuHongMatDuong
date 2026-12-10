"""Example single-image inference; requires compatible original Ultralytics environment."""
import argparse, json
import cv2
from ultralytics import YOLO
from postprocess_v41 import Postprocessor
from visual_features import features

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',required=True);p.add_argument('--config',required=True);p.add_argument('--image',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
    pp=Postprocessor(a.config,a.weights); im=cv2.imread(a.image)
    if im is None:raise ValueError('image not readable')
    model=YOLO(a.weights)
    # Class order must be D00,D10,D20,D40; no automatic guessing.
    aliases=[{'d00','longitudinal_crack'},{'d10','transverse_crack'},{'d20','alligator_crack'},{'d40','pothole'}]
    names=[str(model.names[i]).lower().replace(' ','_') for i in range(4)]
    if len(model.names)!=4 or any(n not in aliases[i] for i,n in enumerate(names)):raise ValueError(f'unexpected detector classes {model.names}')
    r=model.predict(im,imgsz=640,conf=.001,iou=.7,max_det=300,device=a.device,verbose=False)[0]
    import numpy as np
    b=np.column_stack([r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy(),r.boxes.cls.cpu().numpy()])
    f=[features(im,x) for x in b] if pp.visual else None
    if pp.visual and not len(b):f=np.empty((0,78))
    y=pp(b,im.shape[1],im.shape[0],f)
    for x1,y1,x2,y2,conf,c in y:
        k=tuple(map(int,(x1,y1,x2,y2)));cv2.rectangle(im,k[:2],k[2:],(0,255,0),2);cv2.putText(im,f'{["D00","D10","D20","D40"][int(c)]} {conf:.2f}',k[:2],cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
    if not cv2.imwrite(a.out,im):raise IOError('output write failed')
    print(json.dumps({'raw':len(b),'retained':len(y),'out':a.out}))
if __name__=='__main__':main()
