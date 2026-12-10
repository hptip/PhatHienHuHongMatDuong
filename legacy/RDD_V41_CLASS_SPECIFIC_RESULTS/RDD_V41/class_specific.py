"""V4.1: class-specific ranking of existing cached detections, no YOLO training.
Historical fit/selection/calibration/evaluation partitions from V4.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import argparse, json, zipfile, time, hashlib, gc
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
import offline as o

def pack(rows,visual=False):
    # Features computed from predictions only; GT used exclusively for fitting/metrics.
    X=[]; Y=[]; scores=[]; classes=[]; image=[]; conf=[]; all_iou=[]; same_iou=[]; labeled=[]; groups=[]; gt=np.zeros(4,int); slices=[]; pos=0
    for i,r in enumerate(rows):
        p=r['p']; g=r['g'][r['g'][:,0]<4]; cf=r['g'][r['g'][:,0]>=4]
        ov=o.overlaps(p[:,:4],g[:,1:])[0]; ioa=o.overlaps(p[:,:4],cf[:,1:])[1]
        hit=o.matching(p,g,.5,ov)>=0; c=p[:,5].astype(int); n=len(p)
        X.append(o.feature_rows(r,visual).astype('float32')); Y.append(hit); scores.append(p[:,4]);classes.append(c);image.append(np.full(n,i,int))
        all_iou.append(np.max(ov,axis=1,initial=0)); same_iou.append(np.max(np.where(c[:,None]==g[None,:,0],ov,0),axis=1,initial=0))
        conf.append(np.max(ioa,axis=1,initial=0));labeled.append(np.full(n,bool(len(g))))
        gt+=np.bincount(g[:,0].astype(int),minlength=4)
        # Sparse per-image same-class eligible matches. Re-evaluate one-to-one after ranking.
        ix=np.flatnonzero(((c[:,None]==g[None,:,0])&(ov>=.5)).any(axis=1))
        if len(ix):
            groups.append((ix+pos,p[ix],g,ov[ix]))
        slices.append((pos,pos+n));pos+=n
    return dict(x=np.concatenate(X),y=np.concatenate(Y),s=np.concatenate(scores),c=np.concatenate(classes),im=np.concatenate(image),cf=np.concatenate(conf),iou=np.concatenate(all_iou),same=np.concatenate(same_iou),labeled=np.concatenate(labeled),gt=gt,groups=groups,n=len(rows),rows=rows,slices=slices)

def hits(d,s):
    h=np.zeros(len(s),bool)
    for ix,p,g,ov in d['groups']:
        pp=p.copy();pp[:,4]=s[ix]; h[ix]=o.matching(pp,g,.5,ov)>=0
    return h

def cp(d,s,h,c,t):
    i=d['c']==c
    return o.point(h[i],s[i],d['n'],d['gt'][c],t)
def class_ap(d,s,h,c):
    i=d['c']==c
    return o.ap(h[i],s[i],d['gt'][c]) if d['gt'][c] else None

def metrics(d,s,t,targets):
    h=hits(d,s); p=o.point(h,s,d['n'],d['gt'].sum(),t)
    recalls={}
    if p:
        keep=s>=p['threshold']
        for c in range(4):
            recalls[o.CLASSES[c]]=float(np.sum(h&keep&(d['c']==c))/d['gt'][c]) if d['gt'][c] else None
        p['class_recall']=recalls
    cs={o.CLASSES[c]:cp(d,s,h,c,targets[c]) if targets[c] is not None else None for c in range(4)}
    aps={o.CLASSES[c]:class_ap(d,s,h,c) for c in range(4)}
    return dict(global_point=p,class_points=cs,ap50=aps,map50=float(np.mean([x for x in aps.values() if x is not None])))

def train(d,c,mode,dim,hard):
    y=d['y']; neg=(~y)&d['labeled']
    if mode=='confuser': neg=(~y)&(d['cf']>=.5)&(d['iou']<.1)
    if mode=='mixed': neg=((~y)&(d['cf']>=.5)&(d['iou']<.1))|((~y)&(d['iou']>=.1))
    # Fit same-class only; optional operational weighting without dropping any negatives.
    use=(d['c']==c)&(y|neg); x=d['x'][use,:dim]; yy=y[use].astype(int); count=np.bincount(yy,minlength=2)
    if min(count)<30:return None,count.tolist()
    w=None
    if hard:
        w=.25+np.sqrt(np.clip(d['s'][use],0,1)); w*=1+.5*((~y[use])&(d['cf'][use]>=.5))
    clf=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=4,random_state=42)
    clf.fit(x,yy,sample_weight=w);return clf,count.tolist()

def score(clf,d,c,dim):
    i=d['c']==c
    return np.clip(clf.predict_proba(d['x'][i,:dim])[:,1],.01,1)
def apply(d,models,configs):
    s=d['s'].copy()
    for c,cfg in configs.items():
        if cfg is None:continue
        i=d['c']==c;q=score(models[cfg['key']],d,c,cfg['dim']);s[i]*=q**cfg['alpha']
    return s


def anchor_offsets(d,s,t):
    # Anchor score at raw per-class operating recall. Fits ONLY selection during
    # selection, and ONLY calibration after selection; never evaluation.
    raw=d['s']; rh=hits(d,raw); rp=o.point(rh,raw,d['n'],d['gt'].sum(),t)
    h=hits(d,s); result=[]
    for c in range(4):
        m=d['c']==c; n=int((rh&m&(raw>=rp['threshold'])).sum())
        if n==0 or not d['gt'][c]:
            result.append(0.);continue
        pp=cp(d,s,h,c,n/d['gt'][c])
        logit=lambda a:np.log(np.clip(a,1e-9,1-1e-9)/np.clip(1-a,1e-9,1))
        result.append(float(logit(rp['threshold'])-logit(pp['threshold'])) if pp else 0.)
    return result

def anchor_apply(d,s,off):
    z=np.log(np.clip(s,1e-12,1-1e-12)/np.clip(1-s,1e-12,1))+np.asarray(off)[d['c']]
    return 1/(1+np.exp(-z))

def fixed(d,s,thresholds):
    h=hits(d,s); keep=s>=np.array(thresholds)[d['c']]; counts=np.zeros((d['n'],2),int)
    np.add.at(counts[:,0],d['im'][keep&h],1); np.add.at(counts[:,1],d['im'][keep&~h],1)
    per={}
    for c,k in enumerate(o.CLASSES):
        m=keep&(d['c']==c);tp=int((m&h).sum());fp=int((m&~h).sum());gt=int(d['gt'][c])
        patch=(m&~h&(d['cf']>=.5)&(d['iou']<.1))
        per[k]=dict(tp=tp,fp=fp,gt=gt,recall=tp/gt if gt else None,confuser_fp=int(patch.sum()))
    return dict(tp=int(counts[:,0].sum()),fp=int(counts[:,1].sum()),recall=float(counts[:,0].sum()/d['gt'].sum()),fppi=float(counts[:,1].sum()/d['n']),per_class=per,per_image=counts.tolist())

def eval_full(d,s):
    rows=[]
    for r,(a,b) in zip(d['rows'],d['slices']):
        p=r['p'].copy();p[:,4]=s[a:b];rows.append({**r,'p':p})
    return o.metrics(rows,[.1,.2] if d['rows'][0]['region'] else [.5,.55],True)['map5095']

def run(fit,sel,cal,test,model,lane,out):
    vis=all('features' in r for r in fit); dim=83 if vis else 15
    F,S,C,T=[pack(x,vis) for x in (fit,sel,cal,test)]
    dim=F['x'].shape[1]; print('PACK',lane,model,dim,flush=True)
    t=.55 if lane=='RDD' else .2
    sh=hits(S,S['s']);basep=o.point(sh,S['s'],S['n'],S['gt'].sum(),t);keep=S['s']>=basep['threshold']
    targets=[float(np.sum(sh&keep&(S['c']==c))/S['gt'][c]) if S['gt'][c] else None for c in range(4)]
    targets[0]=.45 if lane=='RDD' else .2
    # Do not optimize classes with very few GT or negligible target recall.
    targets=[x if x is not None and x>=.02 and S['gt'][c]>=30 else None for c,x in enumerate(targets)]
    raw=metrics(S,S['s'],t,targets); models={};configs={}; history=[]; train_counts={}
    for c in range(4):
        cfgbest=None; gainbest=.05
        if targets[c] is None: configs[c]=None;continue
        base=raw['class_points'][o.CLASSES[c]]
        if not base or not base['fp']:configs[c]=None;continue
        for mode in (['all'] if lane=='RDD' else ['confuser','mixed']):
            for width in ([16,dim] if vis else [16]):
                for hard in (False,True):
                    key=f'{c}_{mode}_{width}_{int(hard)}'
                    clf,counts=train(F,c,mode,width,hard);train_counts[key]=counts
                    if clf is None:continue
                    models[key]=clf; q=score(clf,S,c,width);i=S['c']==c
                    for alpha in (.125,.25,.5,1.):
                        s=S['s'].copy();s[i]*=q**alpha;h=hits(S,s)
                        p=cp(S,s,h,c,targets[c]);ap=class_ap(S,s,h,c);gain=1-p['fp']/base['fp'] if p else None
                        ok=bool(gain is not None and gain>=.05 and ap>=raw['ap50'][o.CLASSES[c]]-.01)
                        cfg=dict(key=key,dim=width,alpha=alpha)
                        history.append(dict(cls=o.CLASSES[c],config=cfg,point=p,ap50=ap,gain=gain,eligible=ok))
                        if ok and gain>gainbest:gainbest=gain;cfgbest=cfg
        configs[c]=cfgbest
        print('CLASS',lane,model,c,'gain',gainbest if cfgbest else 0,'chosen',cfgbest,flush=True)
    # Class-specific thresholds maintain requested recall on calibration; global single-score guard independently tested.
    # D00-only and all-class combinations selected on selection only. Main criterion: D00 gain >=10%, no class AP loss >1pp;
    # global FP gain >=0 and class recall at global point cannot decline >2pp.
    variants={'raw':{c:None for c in range(4)},'d00_only':{c:configs[c] if c==0 else None for c in range(4)},'all_classes':configs}
    variants['d00_anchored']=variants['d00_only'];variants['all_anchored']=variants['all_classes']
    results_sel={}; chosen='raw'; best=-1
    for name,conf in variants.items():
        s=apply(S,models,conf); off=anchor_offsets(S,s,t) if name.endswith('_anchored') else None
        if off is not None:s=anchor_apply(S,s,off)
        m=metrics(S,s,t,targets)
        base=raw['class_points']['D00']; pp=m['class_points']['D00'];gain=1-pp['fp']/base['fp'] if pp and base and base['fp'] else 0
        gp=m['global_point']; bg=raw['global_point']; global_gain=1-gp['fp']/bg['fp'] if gp and bg['fp'] else 0
        guard=all(gp['class_recall'][k]>=rr-.02 for k,rr in bg['class_recall'].items() if rr is not None) if gp else False
        eligible=(name!='raw' and gain>=.10 and global_gain>=0 and guard and m['map50']>=raw['map50']-.02)
        results_sel[name]=dict(metrics=m,d00_gain=gain,global_gain=global_gain,guard=guard,eligible=eligible,selection_offsets=off)
        if eligible and gain>best:chosen=name;best=gain
    # Full mAP guard before any evaluation. If selected fails, fallback raw.
    raw95=eval_full(S,S['s'])
    chosen='raw'
    for nm in sorted([n for n in variants if results_sel[n]['eligible']],key=lambda n:(-results_sel[n]['d00_gain'],-results_sel[n]['global_gain'])):
        ss=apply(S,models,variants[nm]); off=results_sel[nm]['selection_offsets']
        if off is not None:ss=anchor_apply(S,ss,off)
        selected95=eval_full(S,ss);results_sel[nm]['map5095']=selected95
        if selected95>=raw95-.01:chosen=nm;break
    results_sel['raw']['map5095']=raw95
    path=out/lane/model;path.mkdir(parents=True,exist_ok=True)
    o.dump(path/'selection.json',dict(targets=targets,training_counts=train_counts,candidates=history,variants=results_sel,selected=chosen,configs=variants[chosen],historical=True))
    # No evaluating rejected candidates. Baseline and locked selected only.
    report={}
    for name in ('raw',chosen) if chosen!='raw' else ('raw',):
        cfg=variants[name];cs=apply(C,models,cfg);ts=apply(T,models,cfg)
        off=anchor_offsets(C,cs,t) if name.endswith('_anchored') else None
        if off is not None:cs=anchor_apply(C,cs,off);ts=anchor_apply(T,ts,off)
        cm=metrics(C,cs,t,targets);tm=metrics(T,ts,t,targets)
        gt=cm['global_point']['threshold'] if cm['global_point'] else 1.000001
        thresholds=[cm['class_points'][k]['threshold'] if cm['class_points'][k] else gt for k in o.CLASSES]
        report[name]=dict(calibration=cm,evaluation=tm,locked_class=fixed(T,ts,thresholds),locked_global=fixed(T,ts,[gt]*4),thresholds=thresholds,global_threshold=gt,offsets=off,map5095=eval_full(T,ts))
    o.dump(path/'results.json',report)
    if chosen!='raw':
        joblib.dump({cfg['key']:models[cfg['key']] for cfg in variants[chosen].values() if cfg},path/'rank.joblib')
    o.dump(path/'deploy.json',dict(method=chosen,configs=variants[chosen],global_threshold=report[chosen]['global_threshold'],offsets=report[chosen]['offsets'],class_thresholds=report[chosen]['thresholds'],visual=vis,model=model,lane=lane))
    print('DONE',lane,model,chosen,flush=True)
    return dict(lane=lane,model=model,selected=chosen,selection=results_sel,evaluation={k:{j:v for j,v in a.items() if j not in ('locked_class','locked_global')} for k,a in report.items()})

def main():
    a=argparse.ArgumentParser();a.add_argument('--v2',required=True);a.add_argument('--cache',required=True);a.add_argument('--out',required=True);a.add_argument('--models',nargs='+',default=['A0']);a.add_argument('--lanes',nargs='+',default=['SVRDD','RDD']);a=a.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.v2) as v:lock,ds=o.manifests(v)
    summary=[];errors={}
    with zipfile.ZipFile(a.cache) as z:
        idx=json.loads(z.read('index.json'));assert idx['v2_sha256']==o.filehash(a.v2)
        for lane in a.lanes:
            for model in a.models:
                try:
                    if lane=='RDD':
                        valid=o.load_rows(z,idx['files'][model+'_valid'],ds['valid'],lock);f,s,c=o.split_rdd(valid);t=o.load_rows(z,idx['files'][model+'_test'],ds['test'],lock)
                    else:
                        rows=o.load_rows(z,idx['files'][model+'_SVRDD'],ds['SVRDD'],lock);f,s,c,t=o.split_svrdd(rows)
                    summary.append(run(f,s,c,t,model,lane,out))
                    dp=out/lane/model/'deploy.json';cfg=json.loads(dp.read_text());cfg['model_sha256']=lock['weights'][model];o.dump(dp,cfg)
                except Exception as e:
                    import traceback;traceback.print_exc();errors[lane+'/'+model]=str(e)
                o.dump(out/'summary.json',dict(results=summary,errors=errors,historical=True))
                gc.collect()
if __name__=='__main__':main()
