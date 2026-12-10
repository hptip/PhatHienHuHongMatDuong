import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,collections,csv,time
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib
import core as o,packed as p
from integrity import filehash,validate_row

def z(s):return logit(np.clip(s,1e-8,1-1e-8))
def load(dev,model,cfg):
 rec=json.loads((dev/'records.json').read_text());audit=json.loads((dev/'audit.json').read_text());path=dev/(model+'.jsonl');assert filehash(path)==next(x['sha256'] for x in audit['files'] if x['model']==model)
 role={r:k for k,rr in cfg['regions'].items() for r in rr};out=collections.defaultdict(list)
 with path.open() as f:
  for i,line in enumerate(f):
   r=rec[i];a=json.loads(line);assert role[r['region']]==r['role'];validate_row(a,r,model=='A0')
   out[r['role']].append(dict(id=a['id'],p=o.arr(a['pred'],6),g=o.arr(a['gt'],5),w=r['width'],h=r['height'],region=r['region'],**({'features':np.asarray(a['features'],dtype=np.float32).reshape(-1,78)} if model=='A0' else {})))
 assert sum(map(len,out.values()))==len(rec);return out

def summarize(d,s,cfg,full=False):
 h=p.hits(d,s);out={}
 for t in (cfg['primary_recall'],cfg['secondary_recall'],cfg['diagnostic_recall']):
  a=o.point(h,s,d['n'],d['gt'].sum(),t)
  if a:
   keep=s>=a['threshold'];a['class_recall']={k:float((h&keep&(d['c']==i)).sum()/d['gt'][i]) if d['gt'][i] else None for i,k in enumerate(o.CLASSES)}
  out[str(t)]=a
 out['d00']=p.cp(d,s,h,0,cfg['d00_recall']);out['map50']=float(np.mean([p.class_ap(d,s,h,c) for c in range(4) if d['gt'][c]]))
 if full:out['map5095']=p.eval_full(d,s)
 # Counts on operating point, for diagnosis only.
 a=out[str(cfg['primary_recall'])]
 if a:
  keep=s>=a['threshold'];fp=keep&~h;conf=fp&(d['cf']>=.5)&(d['iou']<.1)
  a['confuser_fp']=int(conf.sum());a['d00_confuser_fp']=int((conf&(d['c']==0)).sum())
  a['fp_per_class']={k:int((fp&(d['c']==i)).sum()) for i,k in enumerate(o.CLASSES)}
 return out

def gain(a,b,k):
 x,y=a.get(k),b.get(k);return 1-y['fp']/x['fp'] if x and y and x['fp'] else None

def guard(a,b,cfg):
 k=str(cfg['primary_recall']);r=a[k];s=b[k];g=gain(a,b,k);sec=gain(a,b,str(cfg['secondary_recall']))
 return bool(r and s and g is not None and g>=0 and sec is not None and sec>=0 and b['map50']>=a['map50']-cfg['max_map50_loss'] and all(s['class_recall'][c] is not None and s['class_recall'][c]>=v-cfg['max_class_recall_loss'] for c,v in r['class_recall'].items() if v is not None))

def train(d,cfg):
 y=d['y'];conf=(d['cf']>=.5)&(d['iou']<.1);bg=d['labeled']&(d['iou']<.1);err=d['labeled']&(d['iou']>=.1)
 masks={'standard':y|bg|conf,'confuser':y|conf,'error':y|bg|conf|err};models={};counts={};target=o.point(y,d['s'],d['n'],d['gt'].sum(),cfg['primary_recall']);assert target
 t=z(target['threshold']);w=.25+np.exp(-np.abs(z(d['s'])-t)/2);kw=dict(max_iter=60,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=4,random_state=cfg['seed'])
 for k,mask in masks.items():
  counts[k]={'positive':int((y&mask).sum()),'negative':int((~y&mask).sum()),'confuser_negative':int((~y&mask&conf).sum())};models[k]=HistGradientBoostingClassifier(**kw).fit(d['x'][mask],y[mask].astype(int),sample_weight=w[mask])
 return models,counts

def evidence(d,models):
 q={k:z(v.predict_proba(d['x'])[:,1]) for k,v in models.items()};q['hybrid']=(q['confuser']+q['error'])/2;return q

def combine(d,q,k,a,off=None):
 if k=='raw':return d['s'].copy()
 return expit(z(d['s'])+a*q[k]+(0 if off is None else np.asarray(off)[d['c']]))

def experiment(rows,visual,cfg,dest):
 dest.mkdir(parents=True,exist_ok=True);F=p.pack(rows['fit'],visual);S=p.pack(rows['selection'],visual);C=p.pack(rows['calibration'],visual);md,counts=train(F,cfg);fq,sq=evidence(F,md),evidence(S,md);rkey=str(cfg['primary_recall']);base=summarize(S,S['s'],cfg,True);history=[dict(source='raw',strength=0.,offsets=None,metrics=base,gain=0.,guard=True)];chosen=history[0]
 for k in cfg['sources']:
  for a in cfg['strengths']:
   fs=combine(F,fq,k,a);off=np.clip(p.anchor_offsets(F,fs,cfg['primary_recall']),-2,2).tolist();ss=combine(S,sq,k,a,off);m=summarize(S,ss,cfg);g=gain(base,m,rkey);history.append(dict(source=k,strength=a,offsets=off,metrics=m,gain=g,guard=guard(base,m,cfg)));print(dest.name,k,a,g,history[-1]['guard'],flush=True)
 for q in sorted([h for h in history[1:] if h['guard']],key=lambda h:-h['gain']):
  s=combine(S,sq,q['source'],q['strength'],q['offsets']);q['metrics']['map5095']=p.eval_full(S,s)
  if q['metrics']['map5095']>=base['map5095']-cfg['max_map5095_loss']:chosen=q;break
 o.dump(dest/'selection.json',{'counts':counts,'history':history,'selected':chosen});cq=evidence(C,md);bcal=summarize(C,C['s'],cfg,True);cs=combine(C,cq,chosen['source'],chosen['strength'],chosen['offsets']);mcal=summarize(C,cs,cfg,True);cg=gain(bcal,mcal,rkey)
 dg=[gain(base,chosen['metrics'],str(cfg['diagnostic_recall'])),gain(bcal,mcal,str(cfg['diagnostic_recall']))];passed=bool(chosen['gain']>=cfg['min_gain'] and cg is not None and cg>=cfg['min_gain'] and guard(bcal,mcal,cfg) and mcal['map5095']>=bcal['map5095']-cfg['max_map5095_loss'] and all(x is None or x>=0 for x in dg))
 o.dump(dest/'calibration.json',{'raw':bcal,'selected':mcal,'gain':cg,'passed':passed,'diagnostic_gain':dg,'threshold':mcal[rkey]['threshold'] if mcal[rkey] else None});joblib.dump(md,dest/'rankers.joblib',compress=3)
 o.dump(dest/'summary.json',{'branch':dest.name,'visual':visual,'method':chosen['source'],'strength':chosen['strength'],'selection_raw':base,'selection_selected':chosen['metrics'],'selection_gain':chosen['gain'],'calibration_raw':bcal,'calibration_selected':mcal,'calibration_gain':cg,'passed':passed,'internal_test':'NOT_RUN','external_test':'NOT_RUN'});print('DONE',dest.name,chosen['gain'],cg,passed,flush=True)

def main():
 a=argparse.ArgumentParser();a.add_argument('--dev',required=True);a.add_argument('--out',required=True);a.add_argument('--model',required=True);a.add_argument('--visual',action='store_true');x=a.parse_args();dev=Path(x.dev);cfg=json.loads(Path(__file__).with_name('protocol.json').read_text());assert json.loads((dev/'protocol.json').read_text())==cfg and x.model in cfg['models'] and (not x.visual or x.model=='A0');rows=load(dev,x.model,cfg);experiment(rows,x.visual,cfg,Path(x.out)/(x.model+('_visual' if x.visual else '_metadata')))
if __name__=='__main__':main()
