import run45 as v
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.special import logit,expit
from lightgbm import LGBMClassifier,LGBMRegressor,LGBMRanker
import core as o,packed as p,develop as old
import joblib
CFG=json.loads(Path(__file__).with_name('protocol_v46.json').read_text())

def models(d):
 s=d['s']; y=d['y'].astype(int); c=d['c']; x=d['x']; z=logit(np.clip(s,1e-8,1-1e-8)); h=p.hits(d,s); point=o.point(h,s,d['n'],d['gt'].sum(),.55);th=logit(point['threshold']); w=.2+2*np.exp(-abs(z-th)/1.2);w[~d['labeled']]*=.35
 hard=LGBMClassifier(**{**v.KW,'n_estimators':140,'num_leaves':31}).fit(x,y,sample_weight=w)
 q=np.where(y==1,.5+.5*d['same'],0);quality=LGBMRegressor(**{**v.KW,'n_estimators':140,'num_leaves':31}).fit(x,q,sample_weight=w)
 rng=np.random.default_rng(42);ids=[];sizes=[]
 for k in range(4):
  ix=rng.permutation(np.flatnonzero(c==k))
  for j in range(0,len(ix),128):
   g=ix[j:j+128]
   if len(g)>1 and y[g].min()!=y[g].max():ids.extend(g);sizes.append(len(g))
 ids=np.array(ids); rank=LGBMRanker(**{**v.KW,'n_estimators':120,'num_leaves':23},objective='lambdarank').fit(x[ids],y[ids],group=sizes,sample_weight=w[ids]);return hard,quality,rank

def evidence(d,md):
 h,q,r=md;x=d['x'];hh=logit(np.clip(h.predict_proba(x)[:,1],1e-7,1-1e-7));qq=logit(np.clip(q.predict(x),.005,.995));rr=r.predict(x);return {'hard':hh,'quality':qq,'pairrank':rr,'hybrid':(hh+qq)/2}

def main():
 a=argparse.ArgumentParser();a.add_argument('--dev',required=True);a.add_argument('--out',required=True);args=a.parse_args();dev=Path(args.dev);dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True);assert json.loads((dev/'protocol.json').read_text())==v.LEG;records=json.loads((dev/'records.json').read_text());assert all(r['split'] in ('valid','val') for r in records);lock=json.loads((dev/'lock.json').read_text());manifest=json.loads((dev/'manifest.json').read_text());rows=old.load(dev,'A0',records,lock,manifest['A0']);fit,sel,cal=o.split_rdd(rows)
 F=p.pack(fit);S=p.pack(sel);base=v.summ(S,S['s'],True);y,m=v.targets(fit,F);groups=o.grouping(fit);fold=np.array([int(hashlib.sha256(('box'+g).encode()).hexdigest()[:8],16)%2 for g in groups])[F['im']];delta=np.zeros_like(y)
 for k in range(2):
  md=v.fit_box(F,y,m&(fold!=k));delta[fold==k]=v.predict_box({'x':F['x'][fold==k]},md)
 boxes=v.fit_box(F,y,m);b=CFG['box_strength'];ff=p.pack(v.corrected(fit,F,delta,b));ss=p.pack(v.corrected(sel,S,v.predict_box(S,boxes),b));md=models(ff);ef=evidence(ff,md);es=evidence(ss,md);rh=p.hits(F,F['s']);rp=o.point(rh,F['s'],F['n'],F['gt'].sum(),.55);hist=[]
 for source in CFG['rank_sources']:
  for a in CFG['strengths']:
   fs=v.score(ff,ef[source],a);h=p.hits(ff,fs);off=[]
   for k in range(4):
    n=int((rh&(F['c']==k)&(F['s']>=rp['threshold'])).sum());q=p.cp(ff,fs,h,k,n/F['gt'][k]) if n else None;off.append(float(np.clip(logit(rp['threshold'])-logit(q['threshold']),-2,2)) if q else 0.)
   sc=v.score(ss,es[source],a,off);m=v.summ(ss,sc);e=dict(source=source,strength=a,offsets=off,metrics=m,gain=v.gain(base,m),guard=v.guard(base,m));hist.append(e);print(source,a,e['gain'],e['guard'],flush=True)
   o.dump(dest/'progress.json',{'history':hist})
 chosen=None
 for e in sorted([e for e in hist if e['guard']],key=lambda e:-e['gain']):
  sc=v.score(ss,es[e['source']],e['strength'],e['offsets']);e['metrics']['map5095']=p.eval_full(ss,sc)
  if e['metrics']['map5095']>=base['map5095']-.01:chosen=e;break
 result={'history':hist,'selection_raw':base,'selected':chosen,'calibration':'NOT_RUN','internal_test':'NOT_RUN','external_test':'NOT_RUN','status':'HOLD_DEVELOPMENT'};o.dump(dest/'summary.json',result);joblib.dump({'box':boxes,'rank':md},dest/'models.joblib',compress=3)
 if chosen is not None and chosen['gain']>=.2:
  C=p.pack(cal);bc=v.summ(C,C['s'],True);cc=p.pack(v.corrected(cal,C,v.predict_box(C,boxes),b));cs=v.score(cc,evidence(cc,md)[chosen['source']],chosen['strength'],chosen['offsets']);mc=v.summ(cc,cs,True);cg=v.gain(bc,mc);result['calibration']={'raw':bc,'selected':mc,'gain':cg};result['status']='OWN_GATE_PASS_NEEDS_EQUAL_BASELINE' if cg>=.2 and v.guard(bc,mc) and mc['map5095']>=bc['map5095']-.01 else 'HOLD_DEVELOPMENT';o.dump(dest/'summary.json',result)
 print('DONE',None if chosen is None else chosen['gain'],result['status'],flush=True)
if __name__=='__main__':main()
