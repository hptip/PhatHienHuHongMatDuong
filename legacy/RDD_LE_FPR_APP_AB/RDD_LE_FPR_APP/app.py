"""Local-only A/B demonstration. Does not train or change frozen files."""
from pathlib import Path
import sys, json, base64, csv, gzip, threading, time, io, hashlib, os, argparse, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from postprocess_final import Postprocessor, filehash
import core
import numpy as np
import warnings
# LightGBM expects named columns at fit; the frozen pipeline intentionally uses identical ordered arrays.
warnings.filterwarnings("ignore", message="X does not have valid feature names, but LGBM.*", category=UserWarning, module="sklearn.utils.validation")
PP=Postprocessor(ROOT/'frozen')
assert filehash(ROOT/'frozen'/'best.pt')==PP.cfg['weights']['A0'], 'Incorrect A0 weights'
TA=float(PP.cfg['thresholds']['A0']); TB=float(PP.threshold)
LOCK=threading.Lock(); MODEL=None; DEVICE=None; CACHE=None; MAX_BODY=32*1024*1024
CLASSES=['Nứt dọc','Nứt ngang','Nứt chân chim','Ổ gà']

def load_cache():
 global CACHE
 if CACHE is None:
  p=ROOT/'data'/'calibration.jsonl.gz';meta=json.loads((ROOT/'data'/'cache_manifest.json').read_text())
  if filehash(p)!=meta['sha256']: raise ValueError('Cache không khớp SHA-256')
  with gzip.open(p,'rt',encoding='utf-8') as f: rows=[json.loads(x) for x in f]
  if len(rows)!=meta['images'] or len({r['id'] for r in rows})!=len(rows): raise ValueError('Cache không hợp lệ')
  CACHE=rows
 return CACHE

def parse_labels(text,w,h):
 if text is None: return None
 if not isinstance(text,str): raise ValueError('Nhãn phải là văn bản YOLO .txt')
 g=[]
 for i,line in enumerate(text.splitlines(),1):
  if not line.strip(): continue
  try: c,x,y,bw,bh=map(float,line.split())
  except Exception: raise ValueError(f'Nhãn dòng {i}: cần 5 giá trị class cx cy w h')
  if not np.isfinite([c,x,y,bw,bh]).all() or c not in (0,1,2,3) or not (0<=x<=1 and 0<=y<=1 and 0<bw<=1 and 0<bh<=1): raise ValueError(f'Nhãn dòng {i}: lớp 0–3, tọa độ chuẩn hóa 0–1')
  a=np.array([x-bw/2,y-bh/2,x+bw/2,y+bh/2]);
  if (a<-.002).any() or (a>1.002).any(): raise ValueError(f'Nhãn dòng {i}: box vượt ảnh')
  a=a.clip(0,1)*[w,h,w,h];g.append([c,*a])
 return np.asarray(g,float).reshape(-1,5)

def compare(pred,w,h,gt=None):
 p=np.asarray(pred,float).reshape(-1,6)
 t=time.perf_counter(); q=PP(p,w,h,filter=False); post_ms=(time.perf_counter()-t)*1000
 if len(p)!=len(q) or not np.array_equal(p[:,5],q[:,5]): raise RuntimeError('Thứ tự ứng viên thay đổi')
 ret={'a':p.tolist(),'b':q.tolist(),'w':w,'h':h,'gt':None if gt is None else np.asarray(gt).reshape(-1,5).tolist(),'post_ms':post_ms}
 if gt is not None:
  g=np.asarray(gt,float).reshape(-1,5)
  ret['hit_a']=core.matching(p,g,.5).tolist(); ret['hit_b']=core.matching(q,g,.5).tolist()
 return ret

def fixed_point(p,hit,ng,t):
 keep=p[:,4]>=t; tp=int(np.sum(keep&(hit>=0))); fp=int(np.sum(keep&(hit<0)))
 return {'tp':tp,'fp':fp,'fn':int(ng-tp),'recall':tp/ng if ng else None,'precision':tp/(tp+fp) if tp+fp else None}

def verify_cache(target=.55):
 rows=load_cache(); a=[];b=[];ha=[];hb=[];ng=0; n=len(rows); fixed_a=np.zeros(3,int);fixed_b=np.zeros(3,int)
 start=time.perf_counter()
 for r in rows:
  p=np.asarray(r['pred'],float).reshape(-1,6);g=np.asarray(r['gt'],float).reshape(-1,5); q=PP(p,r['w'],r['h'],False); x=core.matching(p,g,.5);y=core.matching(q,g,.5)
  a.extend(p[:,4]);b.extend(q[:,4]);ha.extend(x>=0);hb.extend(y>=0);ng+=len(g)
  for pr,hit,t,tot in [(p,x,TA,fixed_a),(q,y,TB,fixed_b)]:
   z=fixed_point(pr,hit,len(g),t);tot[:]+=[z['tp'],z['fp'],z['fn']]
 def fixed_summary(tot,t):
  tp,fp,fn=map(int,tot);return dict(tp=tp,fp=fp,fn=fn,recall=tp/ng if ng else None,precision=tp/(tp+fp) if tp+fp else None,fppi=fp/n,threshold=t)
 ma=core.point(np.asarray(ha,bool),np.asarray(a),n,ng,target); mb=core.point(np.asarray(hb,bool),np.asarray(b),n,ng,target)
 for m in (ma,mb):
  if m is not None:m["fn"]=ng-m["tp"]
 return dict(n=n,gt=ng,target=target,matched_a=ma,matched_b=mb,fixed_a=fixed_summary(fixed_a,TA),fixed_b=fixed_summary(fixed_b,TB),seconds=time.perf_counter()-start)

def decode(data):
 import cv2
 from PIL import Image
 if not isinstance(data,str): raise ValueError('Thiếu ảnh')
 raw=base64.b64decode(data,validate=True)
 if len(raw)>20*1024*1024: raise ValueError('Ảnh tối đa 20 MB')
 with Image.open(io.BytesIO(raw)) as im:
  if im.width*im.height>24_000_000:raise ValueError('Ảnh vượt 24 triệu pixel')
 frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
 if frame is None:raise ValueError('Không đọc được ảnh')
 return raw,frame

def predict(frame,device):
 global MODEL,DEVICE
 import torch
 from ultralytics import YOLO
 if device not in ('cpu','auto','0'): raise ValueError('Thiết bị không hợp lệ')
 device=('0' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
 if device=='0' and not torch.cuda.is_available():raise ValueError('CUDA không khả dụng, hãy chọn CPU')
 first=MODEL is None or DEVICE!=device
 if MODEL is None:
  m=YOLO(str(ROOT/'frozen'/'best.pt'))
  aliases=[{'d00','longitudinal_crack'},{'d10','transverse_crack'},{'d20','alligator_crack'},{'d40','pothole'}]
  if len(m.names)!=4 or not all(str(m.names[i]).lower().replace(' ','_') in aliases[i] for i in range(4)): raise ValueError(f'Sai thứ tự lớp: {m.names}')
  MODEL=m
 DEVICE=device
 t=time.perf_counter(); r=MODEL.predict(frame,imgsz=640,conf=.001,iou=.7,max_det=300,device=device,verbose=False,half=False)[0]
 p=np.column_stack([r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy(),r.boxes.cls.cpu().numpy()]);return p,(time.perf_counter()-t)*1000,device,first

def image_request(data):
 import cv2
 raw,frame=decode(data.get('image'));h,w=frame.shape[:2];g=parse_labels(data.get('label'),w,h)
 with LOCK:
  p,ms,device,first=predict(frame,data.get('device','auto'));out=compare(p,w,h,g)
 out.update(mode='live',yolo_ms=ms,device=device,first=first,sha256=hashlib.sha256(raw).hexdigest())
 if data.get('preview',True):
  ok,jpg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,90]);
  if not ok: raise ValueError('Không mã hóa được ảnh')
  out['image']=base64.b64encode(jpg.tobytes()).decode('ascii')
 return out

def sample(data):
 r=load_cache()[int(data.get('index',0))]; g=np.asarray(r['gt'],float).reshape(-1,5)
 with LOCK:out=compare(r['pred'],r['w'],r['h'],g)
 out.update(mode='cache',name=r['name'],sha256=r['id'])
 if data.get('image'):
  import cv2
  raw,frame=decode(data['image'])
  if hashlib.sha256(raw).hexdigest()!=r['id'] or frame.shape[:2]!=(r['h'],r['w']): raise ValueError('Ảnh không trùng SHA-256/kích thước với ảnh cache')
  ok,jpg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,90]);
  if not ok:raise ValueError('Không mã hóa được ảnh')
  out['image']=base64.b64encode(jpg.tobytes()).decode('ascii')
 return out

def benchmark():
 with (ROOT/'data'/'benchmark.csv').open() as f:rows=list(csv.DictReader(f))
 return [r for r in rows if r['dataset']=='test' and r['recall_target']=='0.55']

class Handler(BaseHTTPRequestHandler):
 def send(self,code,body,typ='application/json; charset=utf-8'):
  if not isinstance(body,bytes):body=json.dumps(body,ensure_ascii=False,allow_nan=False).encode()
  self.send_response(code);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
 def do_GET(self):
  try:
   if self.path=='/':return self.send(200,(ROOT/'web'/'index.html').read_bytes(),'text/html; charset=utf-8')
   if self.path=='/api/info':
    import importlib.metadata as m
    try:uv=m.version('ultralytics')
    except m.PackageNotFoundError:uv=None
    return self.send(200,dict(a=TA,b=TB,ultralytics=uv,expected_ultralytics='8.4.212',benchmark=benchmark(),samples=[dict(name=r['name'],id=r['id']) for r in load_cache()]))
   self.send(404,{'error':'Không tìm thấy'})
  except Exception as e:self.send(500,{'error':str(e)})
 def do_POST(self):
  try:
   origin=self.headers.get('Origin');host=self.headers.get('Host')
   if host not in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}') or (origin and origin!=f'http://{host}'):return self.send(403,{'error':'Chỉ chấp nhận yêu cầu cục bộ'})
   if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.send(415,{'error':'Yêu cầu JSON'})
   n=int(self.headers.get('Content-Length','0'))
   if not 0<n<=MAX_BODY:return self.send(413,{'error':'Yêu cầu quá lớn'})
   d=json.loads(self.rfile.read(n))
   if self.path=='/api/image':return self.send(200,image_request(d))
   if self.path=='/api/sample':return self.send(200,sample(d))
   if self.path=='/api/verify':
    t=float(d.get('target',.55))
    if not 0<t<=1:raise ValueError('Recall không hợp lệ')
    with LOCK:out=verify_cache(t)
    return self.send(200,out)
   self.send(404,{'error':'Không tìm thấy'})
  except Exception as e:
   import traceback;traceback.print_exc();self.send(400,{'error':str(e),'type':type(e).__name__})

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=7860);p.add_argument('--no-browser',action='store_true');p.add_argument('--verify-cache',action='store_true');a=p.parse_args()
 if a.verify_cache:print(json.dumps(verify_cache(),indent=2));return
 server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler);url=f'http://127.0.0.1:{a.port}';print('RDD A/B:',url,flush=True)
 if not a.no_browser:threading.Timer(.5,lambda:webbrowser.open(url)).start()
 try:server.serve_forever()
 except KeyboardInterrupt:pass
 finally:server.server_close()
if __name__=='__main__':main()
