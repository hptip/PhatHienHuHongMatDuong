"""Single-image example, requires compatible Ultralytics/PyTorch/OpenCV."""
import argparse,json
from postprocess_final import Postprocessor,ROOT,filehash,np

def main():
 import cv2
 from ultralytics import YOLO
 p=argparse.ArgumentParser();p.add_argument('--weights',default=str(ROOT/'frozen'/'best.pt'));p.add_argument('--image',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');a=p.parse_args(); pp=Postprocessor();assert filehash(a.weights)==pp.cfg['weights']['A0'];im=cv2.imread(a.image);assert im is not None,'image unreadable';model=YOLO(a.weights)
 aliases=[{'d00','longitudinal_crack'},{'d10','transverse_crack'},{'d20','alligator_crack'},{'d40','pothole'}];assert len(model.names)==4 and all(str(model.names[i]).lower().replace(' ','_') in aliases[i] for i in range(4)),model.names
 r=model.predict(im,imgsz=640,conf=.001,iou=.7,max_det=300,device=a.device,verbose=False,half=False)[0];b=np.column_stack([r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy(),r.boxes.cls.cpu().numpy()]);out=pp(b,im.shape[1],im.shape[0]);
 for x1,y1,x2,y2,s,c in out:
  k=tuple(map(int,(x1,y1,x2,y2)));cv2.rectangle(im,k[:2],k[2:],(0,255,0),2);cv2.putText(im,f'{["D00","D10","D20","D40"][int(c)]} {s:.2f}',k[:2],cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
 if not cv2.imwrite(a.out,im):raise IOError('output write failed')
 print(json.dumps({'raw':len(b),'retained':len(out),'out':a.out}))
if __name__=='__main__':main()
