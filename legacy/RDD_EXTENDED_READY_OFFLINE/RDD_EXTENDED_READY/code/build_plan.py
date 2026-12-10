"""Offline using old manifests and only A0 SVRDD TRAIN-region prediction rows."""
import argparse,zipfile,collections,csv
from common import *
def build(v2,cache,splits,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(v2) as z:
  lock=json.loads(z.read('reproducibility/final_lock.json'));base=json.loads(z.read('reproducibility/rdd_locked.json'));sv=json.loads(z.read('manifests/SVRDD_locked.json'));wf=json.loads(z.read('manifests/WaterFilled_locked.json'))
  require(hashlib.sha256(z.read('FINAL/best.pt')).hexdigest()==lock['weights']['A0'],'A0 mismatch')
 sp=read(splits);cal=set(sp['calibration']);sel=set(sp['fit'])|set(sp['selection']);require(not cal&sel,'validation overlap')
 for r in base:
  r['role']={'train':'train','test':'test','valid':('calibration' if r['sha256'] in cal else 'selection')}[r['split']]
  if r['split']=='valid':require(r['sha256'] in cal|sel,'unknown valid ID')
 for r in sv:
  region=Path(r['path']).parts[-3];r['region']=region;r['role']={'Chaoyang':'train','Fengtai':'train','Haidian':'selection','Dongcheng':'calibration','Xicheng':'test'}[region]
 ix=Near();parents={}
 def find(x):
  while parents[x]!=x:parents[x]=parents[parents[x]];x=parents[x]
  return x
 for r in wf:
  num=int(Path(r['path']).stem.rsplit('-',1)[-1]);g=f'water_block_{(num-1)//25}';parents.setdefault(g,g);r['group']=g
  for other in ix.find(r):parents[find(g)]=find(other['group'])
  ix.add(r)
 groups=collections.defaultdict(list)
 for r in wf:groups[find(r['group'])].append(r)
 sizes={k:0 for k in ('train','selection','calibration','test')};ratios={'train':.55,'selection':.15,'calibration':.15,'test':.15}
 for g,rr in sorted(groups.items(),key=lambda v:key(v[0])):
  role=max(sizes,key=lambda k:ratios[k]*len(wf)-sizes[k]);sizes[role]+=len(rr)
  for r in rr:r['role']=role;r['group']=g
 ix=Near()
 for r in base:ix.add(r)
 kept=[];drops=[]
 for r in sorted(sv+wf,key=lambda r:({'test':0,'calibration':1,'selection':2,'train':3}[r['role']],key(r['sha256']))):
  hits=ix.find(r)
  if any(x['source']!=r['source'] or x['role']!=r['role'] or x['sha256']==r['sha256'] for x in hits):drops.append({'id':r['sha256'],'source':r['source'],'role':r['role'],'matches':len(hits)});continue
  kept.append(r);ix.add(r)
 train={r['sha256']:r for r in kept if r['source']=='SVRDD' and r['role']=='train'};mined={};h=hashlib.sha256();seen=set()
 with zipfile.ZipFile(cache) as z:
  idx=json.loads(z.read('index.json'));require(idx['v2_sha256']==sha(v2),'cache V2 mismatch');m=idx['files']['A0_SVRDD'];member=m['member'];require(member=='predictions/A0_SVRDD.jsonl','cache member mismatch')
  with z.open(member) as f:
   for i,line in enumerate(f):
    h.update(line);r=sv[i]
    if r['sha256'] not in train:continue
    d=json.loads(line);require(d['id']==r['sha256'] and d['gt']==r['boxes'],'cache row mismatch');seen.add(d['id']);p=np.asarray(d['pred'],float).reshape(-1,6);g=np.asarray(d['gt'],float).reshape(-1,5)
    p=p[(p[:,4]>=.25)&(p[:,5]<=2)];c=g[np.isin(g[:,0],[5,6]),1:];t=g[g[:,0]<4,1:]
    if len(p) and len(c):
     mask=(iou(p[:,:4],c,True).max(1)>=.5)&((iou(p[:,:4],t).max(1)<.1) if len(t) else True);q=p[mask]
     if len(q):mined[d['id']]={'count':len(q),'max_conf':float(q[:,4].max()),'boxes':q.tolist()}
  require(h.hexdigest()==m['sha256'] and seen==set(train),'cache integrity/coverage failure')
 for r in kept:r['hard']=mined.get(r['sha256'],{}).get('max_conf',0.)
 write_lines(out/'base.jsonl',base);write_lines(out/'supplement_candidates.jsonl',kept);dump(out/'hard_patch_candidates.json',mined);dump(out/'weights.json',lock['weights']);dump(out/'quarantined.json',drops)
 stats={s:{k:sum(r['source']==s and r['role']==k for r in base+kept) for k in ('train','selection','calibration','test')} for s in ('RDD2022','SVRDD','WaterFilled')}
 dump(out/'audit.json',{'counts':stats,'quarantined':len(drops),'water_groups':len(groups),'hard_patch_images':len(mined),'hard_patch_boxes':sum(x['count'] for x in mined.values()),'cache_decoded':'A0 SVRDD train only','cache_sha256_verified':True,'v2_sha256':sha(v2),'status':'MANIFEST_READY_IMAGES_NOT_AVAILABLE','water_review_required':True})
 with (out/'water_review.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f);w.writerow(['sha256','source_path','role','group','original_boxes_json','approved','reviewed_boxes_json','note'])
  for r in kept:
   if r['source']=='WaterFilled':w.writerow([r['sha256'],r['path'],r['role'],r['group'],json.dumps(r['boxes']),'','',''])
 print(read(out/'audit.json'))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--v2',required=True);a.add_argument('--cache',required=True);a.add_argument('--splits',required=True);a.add_argument('--out',required=True);x=a.parse_args();build(x.v2,x.cache,x.splits,x.out)
