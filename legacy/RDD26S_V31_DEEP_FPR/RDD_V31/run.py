import argparse, hashlib, json, os, time, zipfile, random, math, traceback
from pathlib import Path
import numpy as np
import cv2
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib

CLASSES=['D00','D10','D20','D40']
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def save(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,indent=2,allow_nan=False)); t.replace(p)
def iou(b,g):
    if not len(g): return np.zeros(0)
    z=np.maximum(0,np.minimum(b[2:],g[:,2:])-np.maximum(b[:2],g[:,:2])).prod(1)
    return z/np.maximum(1e-9,np.maximum(0,b[2:]-b[:2]).prod()+np.maximum(0,g[:,2:]-g[:,:2]).prod(1)-z)
def match(pred,gt,threshold=.5):
    pred=np.asarray(pred,float).reshape(-1,6); gt=np.asarray(gt,float).reshape(-1,5); used=set(); hits=np.zeros(len(pred),bool)
    for j in np.argsort(-pred[:,4],kind='stable'):
        p=pred[j]; ids=[k for k in range(len(gt)) if k not in used and gt[k,0]==p[5]]
        if ids:
            v=iou(p[:4],gt[ids,1:]); k=int(np.argmax(v))
            if v[k]>=threshold: hits[j]=True; used.add(ids[k])
    return hits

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

def evaluate(rows,scores=None,classes=(0,1,2,3),targets=(.5,.55)):
    # Score-ranked, class-aware greedy matching is repeated for each score variant and IoU.
    curves={}; result={}; n=len(rows); total=sum(sum(g[0] in classes for g in r['gt']) for r in rows)
    if not n or not total: raise ValueError('empty evaluation')
    preds=[]; gts=[]
    for i,r in enumerate(rows):
        p=np.array(r['pred'],float).reshape(-1,6); g=np.array(r['gt'],float).reshape(-1,5)
        if scores is not None: p[:,4]=scores[i]
        preds.append(p[np.isin(p[:,5],classes)]); gts.append(g[np.isin(g[:,0],classes)])
    hits=[match(p,g) for p,g in zip(preds,gts)]; flat=np.concatenate(preds); hit=np.concatenate(hits); ids=np.repeat(np.arange(n),[len(p) for p in preds]); order=np.argsort(-flat[:,4],kind='stable'); s=flat[order,4]; tp=np.cumsum(hit[order]); fp=np.cumsum(~hit[order]); ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1] if len(s) else np.array([],int)
    for target in targets:
        ix=ends[tp[ends]>=target*total] if len(ends) else []
        k=str(target); result[k]=None if not len(ix) else {'fppi':float(fp[ix[0]]/n),'recall':float(tp[ix[0]]/total),'threshold':float(s[ix[0]]),'precision':float(tp[ix[0]]/(tp[ix[0]]+fp[ix[0]]))}
    result['max_recall']=float(tp[-1]/total) if len(tp) else 0.; result['n_images']=n; result['n_gt']=total
    result['froc']=[[float(fp[j]/n),float(tp[j]/total),float(s[j])] for j in ends[::max(1,len(ends)//500)]]
    aps=[]
    for t in np.linspace(.5,.95,10):
        vals=[]
        for c in classes:
            ng=sum(int((g[:,0]==c).sum()) for g in gts)
            if not ng: continue
            pp=[p[p[:,5]==c] for p in preds]; gg=[g[g[:,0]==c] for g in gts]; hh=np.concatenate([match(p,g,t) for p,g in zip(pp,gg)]); ss=np.concatenate([p[:,4] for p in pp]); oo=np.argsort(-ss,kind='stable'); tt=np.cumsum(hh[oo]); rr=tt/ng; pr=tt/np.arange(1,len(tt)+1); vals.append(float(np.mean([np.max(pr[rr>=q],initial=0) for q in np.linspace(0,1,101)])))
        aps.append(float(np.mean(vals)))
    result['map50']=aps[0]; result['map5095']=float(np.mean(aps)); return result

def fixed(rows,scores,threshold,classes=(0,1,2,3)):
    tp=fp=ng=neg=alarm=0; cls=np.zeros((4,3),int); per=[]
    for i,r in enumerate(rows):
        p=np.array(r['pred'],float).reshape(-1,6); g=np.array(r['gt'],float).reshape(-1,5); p[:,4]=scores[i] if scores is not None else p[:,4]; p=p[(p[:,4]>=threshold)&np.isin(p[:,5],classes)]; g=g[np.isin(g[:,0],classes)]; h=match(p,g); a=int(h.sum()); b=len(p)-a; tp+=a; fp+=b; ng+=len(g); neg+=not len(g); alarm+=not len(g) and bool(len(p)); per.append([a,b,len(g)])
        for c in classes: cls[c]+=[int((h&(p[:,5]==c)).sum()),int((~h&(p[:,5]==c)).sum()),int((g[:,0]==c).sum())]
    return {'threshold':threshold,'tp':tp,'fp':fp,'recall':tp/max(1,ng),'precision':tp/max(1,tp+fp),'fppi':fp/len(rows),'negative_alarm_rate':alarm/neg if neg else None,'negative_images':neg,'per_class':{CLASSES[c]:{'tp':int(cls[c,0]),'fp':int(cls[c,1]),'gt':int(cls[c,2]),'recall':float(cls[c,0]/max(1,cls[c,2]))} for c in classes},'per_image':per}

def boot(a,b):
    a=np.asarray(a['per_image']); b=np.asarray(b['per_image']); rng=np.random.default_rng(42); n=len(a); d=[]
    for _ in range(1000):
        j=rng.integers(n,size=n); d.append([(b[j,1]-a[j,1]).mean(),(b[j,0]-a[j,0]).sum()/max(1,a[j,2].sum())])
    return {'delta_fppi_ci95':np.quantile(np.array(d)[:,0],[.025,.975]).tolist(),'delta_recall_ci95':np.quantile(np.array(d)[:,1],[.025,.975]).tolist()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--v2',required=True); ap.add_argument('--root',required=True); ap.add_argument('--out',default='V3_FPR_results'); ap.add_argument('--minutes',type=float,default=205); ap.add_argument('--mine',type=int,default=6000); ap.add_argument('--batch',type=int,default=8); ap.add_argument('--old-cache',default=None); ap.add_argument('--preflight',action='store_true'); args=ap.parse_args(); start=time.monotonic(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); root=Path(args.root).resolve(); z=zipfile.ZipFile(args.v2); load=lambda f:json.loads(z.read(f)); lock=load('reproducibility/final_lock.json'); manifest=load('reproducibility/rdd_locked.json'); ext={k:load('manifests/'+k+'_locked.json') for k in ['SVRDD','WaterFilled']}; status={'state':'RUNNING','historical_test':True,'errors':{},'completed':[]}; save(out/'status.json',status)
    def resolve(s):
        p=Path(s); anchor='RoadDamageDetection/'
        return root/str(p).split(anchor,1)[1] if anchor in str(p) else p
    def path(r):
        for k in ['path','yolo_path']:
            if k in r and resolve(r[k]).is_file(): return resolve(r[k])
        raise FileNotFoundError(r['path'])
    def budget():
        if time.monotonic()-start>args.minutes*60: raise TimeoutError('time budget exhausted')
    domains={s:[r for r in manifest if r['split']==s] for s in ['train','valid','test']};
    if not domains['valid']: domains['valid']=[r for r in manifest if r['split']=='val']
    domains.update(ext); assert all(domains[s] for s in ['train','valid','test']); assert all(not ({r['sha256'] for r in domains[a]} & {r['sha256'] for r in domains[b]}) for a,b in [('train','valid'),('train','test'),('valid','test')]), 'cross-split exact duplicate'
    weights=out/'weights'; weights.mkdir(exist_ok=True); a0=weights/'A0.pt'; a0.write_bytes(z.read('FINAL/best.pt')); assert sha(a0)==lock['weights']['A0']; models={'A0':a0}; wanted={v:k for k,v in lock['weights'].items() if k in ['M0','M1','DB_yolov8s','DB_yolo26s','DB_yolo26m']}
    for p in root.rglob('*.pt'):
        budget()
        if p.stat().st_size<2_000_000: continue
        h=sha(p)
        if h in wanted: models[wanted[h]]=p
    audit={}
    for k,rr in domains.items():
        missing=0; bad=0; checked=0
        for j,r in enumerate(rr):
            try:
                p=path(r)
                if j%max(1,len(rr)//32)==0: checked+=1; bad+=sha(p)!=r['sha256']
            except FileNotFoundError: missing+=1
        audit[k]={'images':len(rr),'missing':missing,'hash_mismatch_sample':bad,'hash_checked':checked}
    save(out/'preflight.json',{'datasets':audit,'models':{k:str(v) for k,v in models.items()},'missing_models':sorted(set(wanted.values())-models.keys()),'rfdetr':'not supported in this release; no false comparison'})
    if any(audit[k]['missing'] or audit[k]['hash_mismatch_sample'] for k in ['train','valid','test']): raise RuntimeError('RDD data audit failed')
    if args.preflight: return
    from ultralytics import YOLO
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('GPU required for full run; preflight is CPU-only')
    rng=random.Random(42); mine=list(domains['train']); rng.shuffle(mine); mine=mine[:args.mine]
    # A0 features only; cache raw predictions by immutable input identity, write completed batches.
    def infer(name,domain,rr,feat=False):
        cache=out/'cache'/f'{name}_{domain}.jsonl';
        if args.old_cache and not cache.exists():
            import shutil
            old=Path(args.old_cache)/cache.name
            if old.exists() and old.with_suffix('.identity.json').exists():
                cache.parent.mkdir(exist_ok=True); shutil.copy2(old,cache); shutil.copy2(old.with_suffix('.identity.json'),cache.with_suffix('.identity.json'))
        cache.parent.mkdir(exist_ok=True); identity=hashlib.sha256(json.dumps([lock['weights'][name],feat,[(r['sha256'],r['boxes']) for r in rr]],sort_keys=True).encode()).hexdigest(); meta=cache.with_suffix('.identity.json')
        if meta.exists() and json.loads(meta.read_text())!=identity: raise RuntimeError('cache identity mismatch: '+str(cache))
        if not meta.exists(): save(meta,identity)
        rows=[]
        if cache.exists():
            for line in cache.read_text().splitlines():
                try: rows.append(json.loads(line))
                except json.JSONDecodeError: break
            cache.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        if len(rows)==len(rr): return rows
        model=YOLO(str(models[name])); names=model.names
        from deep import mapping as class_mapping
        mapping=class_mapping(names)
        if set(mapping.values())!=set(range(4)): raise RuntimeError(f'Unverified class mapping {names}')
        with cache.open('a') as f:
            for j in range(len(rows),len(rr),args.batch):
                budget(); batch=rr[j:j+args.batch]; ims=[cv2.imread(str(path(r))) for r in batch]
                if any(im is None or im.shape[:2]!=(r['height'],r['width']) for im,r in zip(ims,batch)): raise RuntimeError('image decode/dimension mismatch')
                results=model.predict(ims,imgsz=640,conf=.001,iou=.7,max_det=300,device=0,verbose=False)
                for r,im,res in zip(batch,ims,results):
                    p=res.boxes.data.detach().cpu().numpy(); pred=[[float(x) for x in q[:5]]+[mapping[int(q[5])]] for q in p if int(q[5]) in mapping]; row={'id':r['sha256'],'gt':r['boxes'],'pred':pred}
                    if feat: row['features']=[features(im,q) for q in pred]
                    rows.append(row); f.write(json.dumps(row)+'\n')
                f.flush()
        del model; torch.cuda.empty_cache(); return rows
    def fit(rows,mode):
        X=[]; Y=[]
        for r in rows:
            g=np.asarray(r['gt'],float).reshape(-1,5)
            for p,f in zip(r['pred'],r['features']):
                overlap=iou(np.asarray(p[:4]),g[:,1:]); pos=bool(np.any((g[:,0]==p[5])&(overlap>=.5))); neg=bool(len(g) and np.max(overlap,initial=0)<.1 and p[4]>=.05)
                # Empty annotations and ambiguous overlaps excluded; remaining negatives are weak labels.
                if pos or neg: X.append(f[:10] if mode=='geometry' else f); Y.append(int(pos))
        if min(np.bincount(Y,minlength=2))<100: raise RuntimeError('insufficient positive/negative candidates')
        clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=2,random_state=42); clf.fit(np.asarray(X),Y); joblib.dump(clf,out/f'{mode}.joblib'); save(out/f'{mode}_training.json',{'positive':sum(Y),'negative':len(Y)-sum(Y),'weak_labels':True}); return clf
    def rescore(rows,clf,mode,alpha):
        lengths=[len(r['pred']) for r in rows]; x=np.asarray([f for r in rows for f in r['features']],float); s=np.asarray([p[4] for r in rows for p in r['pred']],float); q=clf.predict_proba(x[:,:10] if mode=='geometry' else x)[:,1] if len(x) else np.array([]); return np.split(s*np.clip(q,.01,1)**alpha,np.cumsum(lengths)[:-1])
    from deep import Encoder, encode, fit as deepfit, cols, score
    val=infer('A0','valid',domains['valid'],True); base=evaluate(val); save(out/'validation_A0.json',base)
    train=infer('A0','mine',mine,True); candidates=[]; clfs={}; deep_error=None
    try:
        enc=Encoder().cuda().eval(); torch.save(enc.state_dict(),out/'encoder.pt')
        tx,ty,ti=encode(train,mine,path,enc,budget,'cuda',True); vx,vy,vi=encode(val,domains['valid'],path,enc,budget,'cuda')
        assert min(np.bincount(ty,minlength=2))>=100
        save(out/'deep_training.json',{'positive':int(ty.sum()),'negative':int(len(ty)-ty.sum()),'weak_labels':True,'frozen_imagenet_encoder':True})
        for mode,balanced in [('meta',False),('object',False),('context',False),('context',True)]:
            budget(); key=mode+('_balanced' if balanced else ''); clf=deepfit(tx[:,cols(mode)],ty,mode,balanced,'cuda',budget); clfs[key]=clf; torch.save(clf.state_dict(),out/(key+'.pt'))
            for alpha in [.25,.5,1.]:
                budget(); sc=score(clf,vx,vi,val,mode,alpha,'cuda'); m=evaluate(val,sc); candidates.append({'mode':mode,'key':key,'alpha':alpha,'metrics':m}); save(out/'validation_candidates.json',candidates)
    except TimeoutError: raise
    except Exception as e:
        deep_error=str(e); status['errors']['deep']=deep_error; save(out/'status.json',status); traceback.print_exc()
    def gain(m):
        x=m['0.55']; y=base['0.55']; return 1-x['fppi']/y['fppi'] if x and y and y['fppi']>0 else -1
    meta_gain=max([gain(c['metrics']) for c in candidates if c['mode']=='meta'],default=0.)
    eligible=[c for c in candidates if c['mode']!='meta' and gain(c['metrics'])>=.2 and gain(c['metrics'])>meta_gain and c['metrics']['map50']>=base['map50']-.02 and c['metrics']['map5095']>=base['map5095']-.01]
    chosen=max(eligible,key=lambda c:gain(c['metrics'])) if eligible else None
    selection={'selected':chosen,'baseline_threshold':base['0.55']['threshold'] if base['0.55'] else None,'reason':'validation only; 20% FPPI reduction at R55, beat metadata-only and AP guardrails','historical_test':True}; save(out/'selection.json',selection)
    if chosen: save(out/'inference_config.json',{'mode':chosen['mode'],'head':chosen['key']+'.pt','encoder':'encoder.pt','alpha':chosen['alpha'],'threshold':chosen['metrics']['0.55']['threshold'],'imgsz':640,'score_floor':.001,'model_sha256':lock['weights']['A0']})
    results={}; fixed_thresholds={}
    for domain in ['test','SVRDD','WaterFilled']:
        if audit[domain]['missing'] or audit[domain]['hash_mismatch_sample']:
            status['errors'][domain]='missing or mismatched dataset'; save(out/'status.json',status); continue
        for name in ['A0','DB_yolo26s','DB_yolov8s','DB_yolo26m','M0','M1']:
            if name not in models: continue
            try:
                budget()
                if name not in fixed_thresholds:
                    vv=val if name=='A0' else infer(name,'valid',domains['valid']); vm=base if name=='A0' else evaluate(vv); fixed_thresholds[name]=vm['0.55']['threshold'] if vm['0.55'] else None
                    save(out/f'validation_{name}.json',vm)
                rr=infer(name,domain,domains[domain],name=='A0'); classes=(3,) if domain=='WaterFilled' else (0,1,2,3); targets=(.5,.55) if domain=='test' else ((.1,.2) if domain=='SVRDD' else (.005,.01)); m=evaluate(rr,classes=classes,targets=targets); th=fixed_thresholds[name]; m['fixed']=fixed(rr,None,th,classes) if th is not None else None; results[f'{name}/{domain}']=m
                if name=='A0' and chosen:
                    ex,_,ei=encode(rr,domains[domain],path,enc,budget,'cuda'); sc=score(clfs[chosen['key']],ex,ei,rr,chosen['mode'],chosen['alpha'],'cuda'); mm=evaluate(rr,sc,classes,targets); mm['fixed']=fixed(rr,sc,chosen['metrics']['0.55']['threshold'],classes); mm['paired_bootstrap']=boot(m['fixed'],mm['fixed']) if m['fixed'] else None; results[f'FPR/{domain}']=mm
                save(out/'benchmark.json',results); status['completed'].append(f'{name}/{domain}'); save(out/'status.json',status)
            except TimeoutError: raise
            except Exception as e: status['errors'][f'{name}/{domain}']=str(e); save(out/'status.json',status)
    if set(wanted.values())-models.keys(): status['errors']['missing_models']=sorted(set(wanted.values())-models.keys())
    status['state']='COMPLETE_SCOPE' if not status['errors'] else 'PARTIAL'; save(out/'status.json',status)

if __name__=='__main__':
    import sys
    try: main()
    except Exception as e:
        o=Path(sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else 'V3_FPR_results'); p=o/'status.json'; st=json.loads(p.read_text()) if p.exists() else {}; st['state']='TIME_LIMIT' if isinstance(e,TimeoutError) else 'FAILED'; st['fatal']=str(e); save(p,st); traceback.print_exc(); sys.exit(1)

