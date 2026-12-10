import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.special import logit,expit
from lightgbm import LGBMRegressor,LGBMClassifier
import joblib
import core as o,packed as p,develop as old
HERE=Path(__file__).parent; CFG=json.loads((HERE/'protocol_v45.json').read_text()); LEG=json.loads((HERE/'protocol.json').read_text()); BASE=o.feature_rows

def feat(r,visual=False):
 b=r['p'];n=len(b);x=BASE(r,False)
 if not n:return np.empty((0,60),np.float32)
 wh=np.maximum(b[:,2:4]-b[:,:2],1);ctr=(b[:,2:4]+b[:,:2])/2;s=b[:,4];c=b[:,5].astype(int);ov,ioa=o.overlaps(b[:,:4],b[:,:4]);np.fill_diagonal(ov,0);np.fill_diagonal(ioa,0);same=c[:,None]==c[None,:];higher=s[None,:]>s[:,None];eye=~np.eye(n,dtype=bool);ds=np.abs(ctr[:,None,:]-ctr[None,:,:])/wh[:,None,:];fs=[]
 for m in (same&eye,~same&eye):
  for t in (.1,.3,.5):
   a=m&(ov>=t);fs.extend([a.sum(1),np.max(np.where(a,s[None,:],0),axis=1),np.sum(a*s[None,:],axis=1)])
  for t in (.3,.7):
   a=m&(ioa>=t);fs.extend([a.sum(1),np.max(np.where(a,s[None,:],0),axis=1)])
  a=m&(ds[:,:,0]<1)&(ds[:,:,1]<1);fs.extend([a.sum(1),np.max(np.where(a,s[None,:],0),axis=1)])
  fs.extend([np.max(np.where(m&higher,ioa,0),axis=1),np.max(np.where(m&higher,ioa.T,0),axis=1)])
 for k in range(4):
  a=c==k;fs.extend([np.full(n,a.sum()),np.full(n,np.max(s[a],initial=0))])
 fs.extend([higher.sum(1),(same&higher).sum(1)])
 return np.column_stack([x,*fs]).astype(np.float32)
o.feature_rows=feat

def targets(rows,d):
 y=np.zeros((len(d['s']),4));mask=np.zeros(len(y),bool)
 for r,(a,b) in zip(rows,d['slices']):
  pr=r['p'];gt=r['g'];
  if not len(pr) or not len(gt):continue
  ov=o.overlaps(pr[:,:4],gt[:,1:])[0];ov=np.where(pr[:,5,None]==gt[None,:,0],ov,0);j=ov.argmax(1);wh=np.maximum(pr[:,2:4]-pr[:,:2],1);gh=np.maximum(gt[j,3:5]-gt[j,1:3],1);ctr=(pr[:,2:4]+pr[:,:2])/2;gc=(gt[j,3:5]+gt[j,1:3])/2;y[a:b]=np.column_stack([(gc-ctr)/wh,np.log(gh/wh)]).clip(-.8,.8);mask[a:b]=ov[np.arange(len(pr)),j]>=.2
 return y,mask
KW=dict(n_estimators=80,num_leaves=23,min_child_samples=40,reg_lambda=5,learning_rate=.055,n_jobs=1,verbosity=-1,random_state=42)
def fit_box(d,y,m):return [LGBMRegressor(**KW).fit(d['x'][m],y[m,k],sample_weight=.25+np.sqrt(d['s'][m])) for k in range(4)]
def predict_box(d,md):return np.column_stack([m.predict(d['x']) for m in md]).clip(-.6,.6)
def corrected(rows,d,delta,a):
 out=[]
 for r,(i,j) in zip(rows,d['slices']):
  pr=r['p'].copy();wh=np.maximum(pr[:,2:4]-pr[:,:2],1);ctr=(pr[:,2:4]+pr[:,:2])/2;rr=delta[i:j]*a;ctr+=wh*rr[:,:2];wh*=np.exp(rr[:,2:]);pr[:,:2]=ctr-wh/2;pr[:,2:4]=ctr+wh/2;pr[:,[0,2]]=pr[:,[0,2]].clip(0,r['w']);pr[:,[1,3]]=pr[:,[1,3]].clip(0,r['h']);out.append({**r,'p':pr})
 return out

def fit_rank(d):
 w=.15+np.sqrt(d['s']);w[~d['labeled']]*=.35;y=d['y'].astype(int);return LGBMClassifier(**KW).fit(d['x'],y,sample_weight=w)
def ev(d,m):return logit(np.clip(m.predict_proba(d['x'])[:,1],1e-7,1-1e-7))
def score(d,e,a,off=None):
 if a==0:return d['s'].copy()
 return expit(logit(np.clip(d['s'],1e-8,1-1e-8))+a*e+(0 if off is None else np.asarray(off)[d['c']]))
def summ(d,s,full=False):
 a=old.summarize(d,s,LEG)
 if full:a['map5095']=p.eval_full(d,s)
 return a
def gain(a,b,k='0.55'):return old.gain(a,b,k)
def guard(a,b):return old.guard(a,b,LEG) and gain(a,b,'0.6') is not None and gain(a,b,'0.6')>=0

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dev',required=True);ap.add_argument('--model',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();dev=Path(args.dev);dest=Path(args.out)/args.model;dest.mkdir(parents=True,exist_ok=True);assert json.loads((dev/'protocol.json').read_text())==LEG;assert args.model in LEG['models'];records=json.loads((dev/'records.json').read_text());assert all(r['split'] in ('valid','val') for r in records);lock=json.loads((dev/'lock.json').read_text());manifest=json.loads((dev/'manifest.json').read_text());rows=old.load(dev,args.model,records,lock,manifest[args.model]);fit,sel,cal=o.split_rdd(rows);print('splits',list(map(len,(fit,sel,cal))),flush=True)
 F=p.pack(fit);S=p.pack(sel);base=summ(S,S['s'],True);y,m=targets(fit,F);groups=o.grouping(fit);fold=np.array([int(hashlib.sha256(('box'+g).encode()).hexdigest()[:8],16)%2 for g in groups])[F['im']];delta=np.zeros_like(y)
 for k in range(2):
  md=fit_box(F,y,m&(fold!=k));delta[fold==k]=predict_box({'x':F['x'][fold==k]},md)
 boxes=fit_box(F,y,m);ds=predict_box(S,boxes);print('box training',int(m.sum()),flush=True)
 raw=dict(box=0,rank=0,offsets=None,metrics=base,gain=0.,guard=True);hist=[raw];rankers={};rh=p.hits(F,F['s']);rp=o.point(rh,F['s'],F['n'],F['gt'].sum(),.55)
 for b in CFG['box_strengths']:
  ff,ss=(F,S) if b==0 else (p.pack(corrected(fit,F,delta,b)),p.pack(corrected(sel,S,ds,b)));rank=fit_rank(ff);rankers[b]=rank;ef=ev(ff,rank);es=ev(ss,rank)
  for a in [0]+CFG['rank_strengths']:
   if b==0 and a==0:continue
   fs=score(ff,ef,a);h=p.hits(ff,fs);off=[]
   for k in range(4):
    n=int((rh&(F['c']==k)&(F['s']>=rp['threshold'])).sum());q=p.cp(ff,fs,h,k,n/F['gt'][k]) if n else None;off.append(float(np.clip(logit(rp['threshold'])-logit(q['threshold']),-2,2)) if q else 0.)
   if a==0:off=None
   sc=score(ss,es,a,off);v=summ(ss,sc);entry=dict(box=b,rank=a,offsets=off,metrics=v,gain=gain(base,v),guard=guard(base,v));hist.append(entry);print(args.model,b,a,entry['gain'],entry['guard'],flush=True)
  o.dump(dest/'progress.json',{'history':hist})
 chosen=raw
 for e in sorted([v for v in hist[1:] if v['guard']],key=lambda v:-v['gain']):
  b=e['box'];ss=S if b==0 else p.pack(corrected(sel,S,ds,b));sc=score(ss,ev(ss,rankers[b]),e['rank'],e['offsets']);e['metrics']['map5095']=p.eval_full(ss,sc)
  if e['metrics']['map5095']>=base['map5095']-.01:chosen=e;break
 o.dump(dest/'selection.json',{'history':hist,'selected':chosen,'training_pairs':int(m.sum())});C=p.pack(cal);bc=summ(C,C['s'],True);b=chosen['box'];cc=C if b==0 else p.pack(corrected(cal,C,predict_box(C,boxes),b));sc=score(cc,ev(cc,rankers[b]),chosen['rank'],chosen['offsets']);mc=summ(cc,sc,True);cg=gain(bc,mc);passed=bool(chosen['gain']>=.2 and cg is not None and cg>=.2 and guard(bc,mc) and mc['map5095']>=bc['map5095']-.01);o.dump(dest/'summary.json',dict(model=args.model,selected=chosen,selection_raw=base,calibration_raw=bc,calibration_selected=mc,calibration_gain=cg,passed_own_gate=passed,internal_test='NOT_RUN',external_test='NOT_RUN',input_sha256=manifest[args.model]['sha256']));joblib.dump({'box':boxes,'rank':rankers[b]},dest/'model.joblib',compress=3);print('DONE',args.model,chosen['gain'],cg,passed,flush=True)
if __name__=='__main__':main()
