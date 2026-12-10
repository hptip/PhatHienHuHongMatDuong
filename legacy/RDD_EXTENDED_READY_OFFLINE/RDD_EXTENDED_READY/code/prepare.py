"""Materialize only verified source images; train, selection, calibration and test remain separate."""
import argparse,csv,shutil,collections
from PIL import Image
from common import *
ROLES=('train','selection','calibration','test')
def resolve(root,p):
 p=Path(p)
 if p.is_file():return p.resolve()
 text=str(p).replace('\\','/');tail=text.split('/RoadDamageDetection/',1)
 if len(tail)==2:
  q=root/tail[1]
  if q.is_file():return q.resolve()
 q=root/p
 if q.is_file():return q.resolve()
 raise FileNotFoundError(str(p))
def phash(p):
 # imagehash-compatible DCT (64-bit); recompute old hashes if sample mismatch.
 from scipy.fftpack import dct
 with Image.open(p) as im:a=np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),float)
 d=dct(dct(a,axis=0),axis=1)[:8,:8];return int(''.join('1' if v else '0' for v in (d>np.median(d)).flatten()),2)
def yolo_boxes(path,w,h,max_class=8):
 out=[]
 for l in Path(path).read_text(encoding='utf-8-sig').splitlines():
  if not l.strip():continue
  a=l.split();require(len(a)==5,'expected YOLO detection labels, not masks: '+str(path));c,x,y,bw,bh=map(float,a);require(c==int(c) and 0<=c<=max_class,'bad class');out.append([int(c),(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
 return out
def new_records(csvpath,root):
 if not csvpath.exists():return []
 out=[];groups={}
 with csvpath.open(encoding='utf-8-sig',newline='') as f:
  for a in csv.DictReader(f):
   if a.get('approved','').strip()!='YES':continue
   require(all(a.get(k,'').strip() for k in ('image','label','source','license','group','role')),'approved row missing required metadata');require(a['role'] in ROLES,'invalid role');require(a['source'] not in ('RDD2022','SVRDD','WaterFilled'),'reserved source name');g=(a['source'],a['group']);require(groups.setdefault(g,a['role'])==a['role'],'same capture group in two splits')
   p=resolve(ROOT,a['image']);l=resolve(ROOT,a['label']);
   with Image.open(p) as im:w,h=im.size;im.verify()
   r=dict(source=a['source'],license=a['license'],group=a['group'],role=a['role'],path=str(p),width=w,height=h,sha256=sha(p),phash=phash(p),boxes=yolo_boxes(l,w,h),hard=0.,reviewed=True);validate_boxes(r);out.append(r)
 return out
def approve_water(supp,review):
 with review.open(encoding='utf-8-sig',newline='') as f: rr=list(csv.DictReader(f))
 require(len({a['sha256'] for a in rr})==len(rr),'duplicate review ID');approved={a['sha256']:a for a in rr if a['approved'].strip()=='YES'};out=[]
 for r in supp:
  if r['source']!='WaterFilled':out.append(r);continue
  a=approved.get(r['sha256'])
  if not a:continue
  require(a['role']==r['role'] and a['group']==r['group'],'review cannot move role/group');require(a['reviewed_boxes_json'].strip(),'approved water row must contain complete reviewed boxes');r=dict(r,boxes=json.loads(a['reviewed_boxes_json']),reviewed=True);validate_boxes(r);require(any(b[0] in (3,8) for b in r['boxes']),'WaterFilled approved image must retain pothole or explicitly exclude it');out.append(r)
 return out
def resolve_and_hash(r,root):
 for field in ('yolo_path','path'):
  if field not in r:continue
  try:p=resolve(root,r[field])
  except FileNotFoundError:continue
  if sha(p)==r['sha256']:r['file']=str(p);return
 raise RuntimeError('missing/hash mismatch: '+r['path'])
def check_ready(allr,p):
 counts={}
 for role in ROLES:
  rr=[r for r in allr if r['role']==role];counts[role]={'images':len(rr),'water_negative':sum(any(b[0]==7 for b in r['boxes']) for r in rr),'wet_pothole':sum(b[0]==8 for r in rr for b in r['boxes']),'patch_images':sum(any(b[0] in (5,6) for b in r['boxes']) for r in rr)}
 # These are modest operational minima, not a scientific sample-size guarantee.
 required={'train':(100,100,100),'selection':(30,20,30),'calibration':(30,20,30),'test':(30,20,30)};fails=[]
 for role,(water,wet,patch) in required.items():
  for k,n in zip(('water_negative','wet_pothole','patch_images'),(water,wet,patch)):
   if counts[role][k]<n:fails.append(f'{role} {k}: {counts[role][k]} < {n}')
 dump(p,{'counts':counts,'failures':fails,'ready':not fails});return not fails

def prepare(root,out,review,extra,partial=False):
 root=Path(root).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
 base=rows(ROOT/'plan/base.jsonl');supp=approve_water(rows(ROOT/'plan/supplement_candidates.jsonl'),Path(review));new=new_records(Path(extra),root)
 if not check_ready(base+supp+new,out/'readiness.json') and not partial:raise RuntimeError('BLOCKED: reviewed water/patch data insufficient; see readiness.json. No GPU training.')
 # Never silently continue missing old images. Cache hash results within this run.
 allr=base+supp;verified={};
 for i,r in enumerate(allr):
  validate_boxes(r);k=(r['sha256'],r.get('yolo_path',r['path']))
  if k not in verified:resolve_and_hash(r,root);verified[k]=r['file']
  else:r['file']=verified[k]
  if i%2000==0:print('verified',i,'/',len(allr),flush=True)
 for r in new:r['file']=r['path']
 # Recompute consistent pHash for all old records only when the old algorithm differs on 64 deterministic samples.
 sample=sorted(allr,key=lambda r:key(r['sha256']))[:64];compatible=all(phash(r['file'])==r['phash'] for r in sample)
 if not compatible:
  print('Historical pHash differs; recomputing all images (CPU, preferably offline)',flush=True);pc={}
  for i,r in enumerate(allr):
   if r['sha256'] not in pc:pc[r['sha256']]=phash(r['file'])
   r['phash']=pc[r['sha256']]
   if i%2000==0:print('pHash',i,'/',len(allr),flush=True)
 ix=Near();base_conflicts=[]
 for r in base:
  hits=ix.find(r)
  if any(x['role']!=r['role'] for x in hits):base_conflicts.append(r['sha256'])
  ix.add(r)
 require(not base_conflicts,'RDD base cross-role near duplicates under consistent pHash; audit needed: '+str(base_conflicts[:10]))
 accepted=[];dropped=[]
 for r in sorted(supp+new,key=lambda r:({'test':0,'calibration':1,'selection':2,'train':3}[r['role']],key(r['sha256']))):
  hits=ix.find(r)
  if any(x['role']!=r['role'] or x['source']!=r['source'] or x['sha256']==r['sha256'] for x in hits):dropped.append(r['sha256']);continue
  ix.add(r);accepted.append(r)
 allr=base+accepted;ready=check_ready(allr,out/'readiness.json');dump(out/'prepare_audit.json',{'base':len(base),'supplement':len(accepted),'dropped':dropped,'old_phash_compatible':compatible,'all_image_sha_verified':True,'partial':partial,'ready':ready})
 for role in ROLES:write_lines(out/(role+'.jsonl'),[r for r in allr if r['role']==role])
 if not ready and not partial:raise RuntimeError('BLOCKED after deduplication: see readiness.json')
 print('PREPARED',len(allr),'ready=',ready,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--root',required=True);a.add_argument('--out',required=True);a.add_argument('--water-review',default=str(ROOT/'plan/water_review.csv'));a.add_argument('--extra',default=str(ROOT/'inputs/extra.csv'));a.add_argument('--partial',action='store_true',help='audit only; training still refuses');x=a.parse_args();prepare(x.root,x.out,x.water_review,x.extra,x.partial)
