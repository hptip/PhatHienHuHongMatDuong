"""Development-only experiment. Accepts a directory of validation-only predictions, never full archives."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, json, hashlib, csv, time, gc, sys
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from lightgbm import LGBMRanker
import joblib
import core as o
import packed as p
from integrity import filehash,identity,validate_row

def log(s): print(s,flush=True)
def zlog(s): return logit(np.clip(s,1e-8,1-1e-8))
def load(dev,m,records,lock,meta):
    name=m+'_valid.jsonl'; assert meta['member']==name and meta['domain']=='valid' and meta['model']==m and not meta['features']; assert identity(lock,m,records)==meta['identity']; path=dev/name
    assert filehash(path)==meta['sha256']; rows=[]
    with path.open() as f:
        for i,line in enumerate(f):
            r=json.loads(line);rec=records[i];validate_row(r,rec,False)
            rows.append(dict(id=r['id'],p=o.arr(r['pred'],6),g=o.arr(r['gt'],5),w=rec['width'],h=rec['height'],phash=rec.get('phash'),region=''))
    assert len(rows)==len(records); return rows

def fit_models(d):
    use=d['labeled']; x=d['x'][use]; y=d['y'][use].astype(int); c=d['c'][use]; s=d['s'][use]
    w=.25+np.sqrt(s); params=dict(max_iter=65,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=4,random_state=42)
    shared=HistGradientBoostingClassifier(**params).fit(x,y,sample_weight=w)
    specific={}
    for k in range(4):
        mask=c==k
        if mask.sum() and min(np.bincount(y[mask],minlength=2))>=30: specific[k]=HistGradientBoostingClassifier(**params).fit(x[mask],y[mask],sample_weight=w[mask])
    # Continuous localization quality; duplicate and wrong-class boxes given zero when same-class IoU >= .5 but unmatched.
    quality=d['same'][use].copy(); quality[(quality>=.5)&(y==0)]=0
    reg=HistGradientBoostingRegressor(**params).fit(x,quality,sample_weight=w)
    # Pairwise LambdaRank: randomly group prediction candidates within each class. Groups contain multiple images, not GT features.
    rng=np.random.default_rng(42); ix=[];groups=[]
    for k in range(4):
        ids=rng.permutation(np.flatnonzero(c==k))
        for start in range(0,len(ids),128):
            a=ids[start:start+128]
            if len(a)>1 and y[a].min()!=y[a].max():ix.extend(a);groups.append(len(a))
    ix=np.array(ix,int)
    rank=LGBMRanker(objective='lambdarank',n_estimators=65,num_leaves=15,min_child_samples=30,reg_lambda=4,learning_rate=.06,random_state=42,n_jobs=1,verbosity=-1).fit(x[ix],y[ix],group=groups,sample_weight=w[ix])
    return dict(shared=shared,specific=specific,quality=reg,pairrank=rank),dict(positive=int(y.sum()),negative=int(len(y)-y.sum()),pairs_groups=len(groups),fit_candidates=len(y))

def predictions(d,models):
    x=d['x']; sh=zlog(models['shared'].predict_proba(x)[:,1]);sp=sh.copy()
    for c,clf in models['specific'].items():
        i=d['c']==c
        if i.any():sp[i]=zlog(clf.predict_proba(x[i])[:,1])
    q=zlog(np.clip(models['quality'].predict(x),.01,.99));rank=models['pairrank'].predict(x)
    return dict(shared=sh,specific=sp,hybrid=(sh+sp)/2,quality=q,pairrank=rank,hybrid_quality=(sh+sp+q*2)/4)

def candidates(cfg):
    yield 'raw',None,0.,False
    for k in cfg['candidates']['sources']:
        for a in cfg['candidates']['strengths']:yield f'{k}_{a}',k,a,False
    for k in ('specific','hybrid','quality','pairrank'):
        for a in cfg['candidates']['d00_strengths']:yield f'd00_{k}_{a}',k,a,True

def combine(d,v,source,strength,d00,off=None):
    if source is None:return d['s'].copy()
    z=zlog(d['s']); mask=d['c']==0 if d00 else np.ones(len(z),bool)
    # Residual evidence: combine detector score and learned logit/quality/rank score.
    z[mask]+=strength*v[source][mask]
    if off is not None:z+=np.asarray(off)[d['c']]
    return expit(z)

def summarize(d,s,proto):
    h=p.hits(d,s); r=proto['primary_recall']; out={}
    for target in (proto['secondary_recall'],r,proto['diagnostic_recall']):
        a=o.point(h,s,d['n'],d['gt'].sum(),target)
        if a:
            keep=s>=a['threshold'];a['class_recall']={k:float(np.sum(h&keep&(d['c']==i))/d['gt'][i]) if d['gt'][i] else None for i,k in enumerate(o.CLASSES)}
        out[str(target)]=a
    out['d00']=p.cp(d,s,h,0,proto['d00_recall']);out['map50']=float(np.mean([p.class_ap(d,s,h,c) for c in range(4) if d['gt'][c]]));return out

def gain(base,m,k):
    a,b=base.get(k),m.get(k);return 1-b['fp']/a['fp'] if a and b and a['fp'] else None

def guard(base,m,proto):
    r=str(proto['primary_recall']);a,b=base[r],m[r];g=gain(base,m,r);sec=gain(base,m,str(proto['secondary_recall']))
    return bool(a and b and g is not None and g>=0 and sec is not None and sec>=0 and m['map50']>=base['map50']-proto['max_map50_loss'] and all(b['class_recall'][k] is not None and b['class_recall'][k]>=v-proto['max_class_recall_loss'] for k,v in a['class_recall'].items() if v is not None))

def full(d,s):return p.eval_full(d,s)

def main():
    a=argparse.ArgumentParser();a.add_argument('--dev',required=True);a.add_argument('--out',required=True);a.add_argument('--models',nargs='+');args=a.parse_args();dev=Path(args.dev);out=Path(args.out);out.mkdir(parents=True,exist_ok=True);proto=json.loads((dev/'protocol.json').read_text());assert proto['mode']=='DEVELOPMENT_ONLY' and proto['allowed_domain']=='valid'; assert filehash(dev/'protocol.json')==filehash(Path(__file__).with_name('protocol.json'))
    records=json.loads((dev/'records.json').read_text());assert all(r['split'] in ('valid','val') for r in records);lock=json.loads((dev/'lock.json').read_text());manifest=json.loads((dev/'manifest.json').read_text()); models=args.models or proto['models'];assert set(models)<=set(proto['models']); assert set(manifest)==set(proto['models'])
    rkey=str(proto['primary_recall']);rows_summary=[]; start=time.monotonic()
    for model in models:
        dest=out/model;dest.mkdir(exist_ok=True);rows=load(dev,model,records,lock,manifest[model]);fit,sel,cal=o.split_rdd(rows)
        ids=[set(r['id'] for r in x) for x in (fit,sel,cal)];assert not any(ids[i]&ids[j] for i,j in [(0,1),(0,2),(1,2)]);assert sum(map(len,ids))==len(rows)
        o.dump(dest/'splits.json',{k:[r['id'] for r in v] for k,v in zip(('fit','selection','calibration'),(fit,sel,cal))});log(f'{model} splits {list(map(len,(fit,sel,cal)))}')
        F,S=p.pack(fit),p.pack(sel); md,counts=fit_models(F);fv,sv=predictions(F,md),predictions(S,md);base=summarize(S,S['s'],proto);base['map5095']=full(S,S['s']); hist=[]
        for name,src,strength,d00 in candidates(proto):
            fs=combine(F,fv,src,strength,d00); off=None if src is None else np.clip(p.anchor_offsets(F,fs,proto['primary_recall']),-2,2).tolist();s=combine(S,sv,src,strength,d00,off)
            m=base if src is None else summarize(S,s,proto);g=gain(base,m,rkey);ok=guard(base,m,proto);entry=dict(name=name,source=src,strength=strength,d00_only=d00,offsets=off,metrics=m,gain=g,secondary_gain=gain(base,m,str(proto['secondary_recall'])),d00_gain=gain(base,m,'d00'),guard=ok);hist.append(entry)
            log(f'{model} {name}: R55 gain {g if g is not None else "unreachable"} guard={ok}')
        raw=hist[0]; chosen=raw
        for x in sorted([e for e in hist[1:] if e['guard']],key=lambda e:-e['gain']):
            sc=combine(S,sv,x['source'],x['strength'],x['d00_only'],x['offsets']);x['metrics']['map5095']=full(S,sc)
            if x['metrics']['map5095']>=base['map5095']-proto['max_map5095_loss']:chosen=x;break
        o.dump(dest/'selection.json',dict(training_counts=counts,candidates=hist,selected=chosen['name']))
        # Only the selected configuration and raw are run on calibration. No fallback tuning.
        C=p.pack(cal);cv=predictions(C,md);bcal=summarize(C,C['s'],proto);bcal['map5095']=full(C,C['s']);cs=combine(C,cv,chosen['source'],chosen['strength'],chosen['d00_only'],chosen['offsets']);cm=summarize(C,cs,proto);cm['map5095']=full(C,cs) if chosen['source'] else bcal['map5095']; cg=gain(bcal,cm,rkey)
        passed=bool(chosen['gain'] is not None and chosen['gain']>=proto['selection_min_gain'] and cg is not None and cg>=proto['calibration_min_gain'] and guard(bcal,cm,proto) and cm['map5095']>=bcal['map5095']-proto['max_map5095_loss'])
        o.dump(dest/'calibration.json',dict(raw=bcal,selected=cm,gain=cg,passed=passed,threshold=cm[rkey]['threshold'] if cm[rkey] else None,scope='development only; not test; threshold not a deployment performance estimate'))
        joblib.dump(md,dest/'rankers.joblib',compress=3);o.dump(dest/'candidate.json',dict(name=chosen['name'],source=chosen['source'],strength=chosen['strength'],d00_only=chosen['d00_only'],offsets=chosen['offsets'],threshold=cm[rkey]['threshold'] if cm[rkey] else None,weight_sha256=lock['weights'][model],status='DEVELOPMENT_ONLY_NOT_FROZEN'))
        summary=dict(model=model,selected=chosen['name'],selection_raw=base[rkey],selection_selected=chosen['metrics'][rkey],selection_gain=chosen['gain'],calibration_raw=bcal[rkey],calibration_selected=cm[rkey],calibration_gain=cg,selection_d00_gain=chosen['d00_gain'],calibration_d00_gain=gain(bcal,cm,'d00'),selection_map50=chosen['metrics']['map50'],calibration_map50=cm['map50'],selection_map5095=chosen['metrics']['map5095'],calibration_map5095=cm['map5095'],passed=passed);rows_summary.append(summary)
        log(f'{model} SELECT {chosen["name"]} {chosen["gain"]} CAL {cg} GATE {passed}');o.dump(out/'summary.json',dict(mode='DEVELOPMENT_ONLY',results=rows_summary,test_access=False,elapsed_seconds=time.monotonic()-start));del F,S,C,md,rows,fit,sel,cal,fv,sv,cv;gc.collect()
    a0=next((x for x in rows_summary if x['model']=='A0'),None); complete=set(x['model'] for x in rows_summary)==set(proto['models']); comparable=bool(complete and a0 and all(a0[k] is not None and x[k] is not None and a0[k]['fppi']<x[k]['fppi'] for x in rows_summary if x['model']!='A0' for k in ('selection_selected','calibration_selected')));ready=bool(a0 and a0['passed'] and comparable)
    o.dump(out/'gate.json',dict(status='ELIGIBLE_FOR_MANUAL_FREEZE' if ready else 'HOLD_DEVELOPMENT',a0_pass=bool(a0 and a0['passed']),all_comparators_complete=complete,a0_beats_optimized_comparators=comparable,internal_test='NOT_RUN',external_test='NOT_RUN',automatic_test=False))
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','selected','selection_raw_fp','selection_fp','selection_gain','calibration_raw_fp','calibration_fp','calibration_gain','selection_d00_gain','calibration_d00_gain','gate']);
        for x in rows_summary:w.writerow([x['model'],x['selected'],*[x[k]['fp'] if x[k] else None for k in ('selection_raw','selection_selected')],x['selection_gain'],*[x[k]['fp'] if x[k] else None for k in ('calibration_raw','calibration_selected')],x['calibration_gain'],x['selection_d00_gain'],x['calibration_d00_gain'],x['passed']])
if __name__=='__main__': main()
