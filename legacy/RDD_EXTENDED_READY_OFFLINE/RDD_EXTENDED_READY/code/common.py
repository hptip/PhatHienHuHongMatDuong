import hashlib,json,os,math
from pathlib import Path
from collections import defaultdict
import numpy as np
NAMES=['D00','D10','D20','D40']; ROOT=Path(__file__).resolve().parents[1]
def require(ok,msg):
 if not ok: raise RuntimeError(msg)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write_lines(p,rr):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('w',encoding='utf-8') as f:
  for r in rr:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 t.replace(p)
def rows(p):
 with open(p,encoding='utf-8') as f:return [json.loads(l) for l in f if l.strip()]
def key(s):return int(hashlib.sha256(str(s).encode()).hexdigest()[:16],16)
class Near:
 def __init__(self):self.b=defaultdict(list);self.shas=defaultdict(list)
 def keys(self,h):
  for i,start in enumerate((0,13,26,39,52)):yield i,(h>>start)&((1<<(13 if i<4 else 12))-1)
 def add(self,r):
  self.shas[r['sha256']].append(r)
  for k in self.keys(int(r['phash'])):self.b[k].append(r)
 def find(self,r):
  h=int(r['phash']);cand={id(x):x for k in self.keys(h) for x in self.b.get(k,())};cand.update({id(x):x for x in self.shas.get(r['sha256'],())})
  return [x for x in cand.values() if x['sha256']==r['sha256'] or (h^int(x['phash'])).bit_count()<=4]
def target_boxes(r):return [[3 if int(b[0])==8 else int(b[0]),*b[1:]] for b in r['boxes'] if int(b[0]) in (0,1,2,3,8)]
def validate_boxes(r):
 w,h=r['width'],r['height'];require(w>0 and h>0,'invalid image dimensions')
 for b in r['boxes']:
  require(len(b)==5 and b[0] in range(9) and all(math.isfinite(float(v)) for v in b),'bad box '+str(b))
  _,x,y,X,Y=b;require(-.01<=x<X<=w+.01 and -.01<=y<Y<=h+.01,'box outside image '+str(b))
def iou(a,b,ioa=False):
 a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
 inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2);ar=np.maximum(0,a[:,2:]-a[:,:2]).prod(1)[:,None];br=np.maximum(0,b[:,2:]-b[:,:2]).prod(1)[None,:]
 return inter/np.maximum(1e-12,ar if ioa else ar+br-inter)
def classmap(names):
 aliases=[{'d00','longitudinal_crack'},{'d10','transverse_crack'},{'d20','alligator_crack'},{'d40','pothole'}];out={}
 for i,n in (names.items() if isinstance(names,dict) else enumerate(names)):
  t=str(n).lower().strip().replace(' ','_').replace('-','_');hit=[j for j,a in enumerate(aliases) if t in a];require(len(hit)==1,f'unsupported class {n}');out[int(i)]=hit[0]
 require(len(out)==4 and set(out.values())==set(range(4)),'need exactly four mapped classes');return out
