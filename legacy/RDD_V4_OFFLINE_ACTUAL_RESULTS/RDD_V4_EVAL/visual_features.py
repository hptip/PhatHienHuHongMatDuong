"""Exact 78-D BGR crop descriptor from V3.1 run.py."""
import math
import numpy as np
import cv2

def features(im,p,context=True):
    h,w=im.shape[:2]; x,y,X,Y=map(float,p[:4]); bw=max(1,X-x); bh=max(1,Y-y)
    f=[float(p[4]),*(float(p[5]==k) for k in range(4)),bw/w,bh/h,(x+X)/2/w,(y+Y)/2/h,np.log(bw/bh)]
    for scale in ([1,1.8] if context else [1]):
        cx=(x+X)/2; cy=(y+Y)/2; a=max(0,min(w-1,int(cx-bw*scale/2))); b=max(0,min(h-1,int(cy-bh*scale/2))); c=max(a+1,min(w,int(math.ceil(cx+bw*scale/2)))); d=max(b+1,min(h,int(math.ceil(cy+bh*scale/2))))
        crop=cv2.resize(im[b:d,a:c],(32,32)); gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY); hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        for ch in cv2.split(hsv): f.extend([ch.mean()/255,ch.std()/255])
        dx=cv2.Sobel(gray,cv2.CV_32F,1,0); dy=cv2.Sobel(gray,cv2.CV_32F,0,1); mag,ang=cv2.cartToPolar(dx,dy); hist=np.histogram(ang%np.pi,bins=8,range=(0,np.pi),weights=mag)[0]; f.extend((hist/(hist.sum()+1e-6)).tolist())
        f.extend([gray.mean()/255,gray.std()/255,float(np.mean(cv2.Canny(gray,50,150)>0)),float(np.log1p(cv2.Laplacian(gray,cv2.CV_32F).var()))]); f.extend((cv2.resize(gray,(4,4),interpolation=cv2.INTER_AREA).ravel()/255).tolist())
    return f

