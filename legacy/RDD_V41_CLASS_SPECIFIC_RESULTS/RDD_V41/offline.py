"""CPU-only research from exported predictions. No model inference, no network."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'4')
import argparse, hashlib, json, zipfile, collections, math, csv
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib
from export_cache import manifests, identity, validate_row, filehash, MODELS
CLASSES=('D00','D10','D20','D40')

def dump(path,x):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp'); t.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8'); t.replace(p)
def arr(x,n): return np.asarray(x,dtype=float).reshape(-1,n)
def overlaps(a,b):
    a=arr(a,4); b=arr(b,4); area=lambda x: np.maximum(0,x[:,2:]-x[:,:2]).prod(1)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    return inter/np.maximum(1e-9,area(a)[:,None]+area(b)[None,:]-inter), inter/np.maximum(1e-9,area(a)[:,None])
def matching(p,g,threshold=.5,ov=None):
    ov=overlaps(p[:,:4],g[:,1:])[0] if ov is None else ov
    assigned=np.full(len(p),-1,int); used=np.zeros(len(g),bool)
    valid=(g[None,:,0]==p[:,None,5]) & (ov>=threshold)
    possible=np.flatnonzero(valid.any(axis=1))
    for j in possible[np.argsort(-p[possible,4],kind='stable')]:
        candidates=np.flatnonzero(valid[j]&(~used))
        if len(candidates):
            k=candidates[np.argmax(ov[j,candidates])]; assigned[j]=k; used[k]=True
    return assigned

def prepared(rows):
    return [(r['p'],r['g'][r['g'][:,0]<4],overlaps(r['p'][:,:4],r['g'][r['g'][:,0]<4,1:])[0]) for r in rows]

def rank_arrays(pre,threshold=.5,cls=None):
    hits=[]; scores=[]; classes=[]; images=[]; ng=np.zeros(4,int)
    for i,(p,g,ov) in enumerate(pre):
        ng+=np.bincount(g[:,0].astype(int),minlength=4)
        h=matching(p,g,threshold,ov)>=0
        ix=np.ones(len(p),bool) if cls is None else p[:,5]==cls
        hits.extend(h[ix]); scores.extend(p[ix,4]); classes.extend(p[ix,5].astype(int)); images.extend([i]*int(ix.sum()))
    return np.asarray(hits,bool),np.asarray(scores,float),np.asarray(classes,int),np.asarray(images,int),ng

def point(h,s,n,ng,target):
    if ng<=0 or not len(s): return None
    o=np.argsort(-s,kind='stable'); h=h[o]; s=s[o]; tp=np.cumsum(h); fp=np.cumsum(~h); ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]; ix=ends[tp[ends]>=target*ng-1e-10]
    if not len(ix): return None
    j=ix[0]; return {'threshold':float(s[j]),'recall':float(tp[j]/ng),'fppi':float(fp[j]/n),'precision':float(tp[j]/(tp[j]+fp[j])),'tp':int(tp[j]),'fp':int(fp[j])}

def fixed(pre,t):
    per=[]; cl=np.zeros((4,3),int); neg=alarm=0
    for p,g,ov in pre:
        ix=p[:,4]>=t; pp=p[ix]; h=matching(pp,g,.5,ov[ix])>=0
        per.append([int(h.sum()),int((~h).sum()),len(g)]); neg+=not len(g); alarm+=not len(g) and bool(len(pp))
        for c in range(4): cl[c]+=[int((h&(pp[:,5]==c)).sum()),int((~h&(pp[:,5]==c)).sum()),int((g[:,0]==c).sum())]
    a=np.asarray(per); tp,fp,gt=a.sum(0)
    return {'threshold':float(t),'tp':int(tp),'fp':int(fp),'recall':float(tp/max(1,gt)),'fppi':float(fp/len(pre)),'precision':float(tp/max(1,tp+fp)),'negative_alarm_rate':float(alarm/neg) if neg else None,'per_class':{CLASSES[i]:{'tp':int(x[0]),'fp':int(x[1]),'gt':int(x[2]),'recall':float(x[0]/x[2]) if x[2] else None} for i,x in enumerate(cl)},'per_image':per}

def ap(h,s,ng):
    if not len(s): return 0.
    o=np.argsort(-s,kind='stable'); h=h[o]; s=s[o]; ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]; tp=np.cumsum(h)[ends]; recall=tp/ng; precision=tp/(ends+1); env=np.maximum.accumulate(precision[::-1])[::-1]; ix=np.searchsorted(recall,np.linspace(0,1,101),side='left'); return float(np.mean(np.r_[env,0.][ix]))

def metrics(rows,targets,full=False):
    pre=prepared(rows); h,s,c,im,ng=rank_arrays(pre); out={str(t):point(h,s,len(rows),int(ng.sum()),t) for t in targets}; out['n_images']=len(rows); out['n_gt']=int(ng.sum()); out['max_recall']=float(h.sum()/max(1,ng.sum())); out['d00']={str(t):point(h[c==0],s[c==0],len(rows),ng[0],t) for t in ((.45,.5) if targets[-1]>.3 else (.1,.2))}
    out['map50']=float(np.mean([ap(h[c==i],s[c==i],ng[i]) for i in range(4) if ng[i]])) if ng.sum() else 0.
    if full:
        aps=[out['map50']]
        for t in np.linspace(.55,.95,9):
            hh,ss,cc,_,_=rank_arrays(pre,float(t)); aps.append(float(np.mean([ap(hh[cc==i],ss[cc==i],ng[i]) for i in range(4) if ng[i]])) if ng.sum() else 0.)
        out['map5095']=float(np.mean(aps))
    for t in targets:
        k=str(t)
        if out[k]:
            x=fixed(pre,out[k]['threshold']); out[k]['class_recall']={a:b['recall'] for a,b in x['per_class'].items()}
    return out

def taxonomy(rows,threshold):
    counts=collections.Counter(); conf=collections.Counter(); denom=collections.Counter(); review=[]
    for r in rows:
        p=r['p'][r['p'][:,4]>=threshold]; g=r['g'][r['g'][:,0]<4]; cf=r['g'][r['g'][:,0]>=4]
        ov=overlaps(p[:,:4],g[:,1:])[0]; hits=matching(p,g,.5,ov); ci=overlaps(p[:,:4],cf[:,1:])[1]
        for j,b in enumerate(cf):
            k=int(b[0]); denom[k]+=1; hit=np.any(overlaps(p[:,:4],b[None,1:])[0]>=.3); conf[(k,'overlap_any_iou30')]+=int(hit)
        for j in np.flatnonzero(hits<0):
            c=int(p[j,5]); same=ov[j,g[:,0]==c]; other=ov[j,g[:,0]!=c]; mx=np.max(same,initial=0); oth=np.max(other,initial=0); allov=max(mx,oth)
            typ='duplicate' if mx>=.5 else 'wrong_class' if oth>=.5 else 'localization' if mx>=.1 else 'mixed_low_iou' if allov>=.1 else 'background_or_unlabeled'
            counts[(c,typ)]+=1
            for k in (4,5,6):
                if np.any(ci[j,cf[:,0]==k]>=.5): conf[(k,CLASSES[c]+'_unmatched_ioa50')]+=1
            if c==0 and (typ=='localization' or np.any(ci[j,cf[:,0]==5]>=.5)):
                review.append({'id':r['id'],'type':typ,'score':float(p[j,4]),'box':p[j,:4].tolist(),'max_same_iou':float(mx),'patch_ioa':float(np.max(ci[j,cf[:,0]==5],initial=0))})
    return {'errors':{CLASSES[c]:{k:v for (i,k),v in counts.items() if i==c} for c in range(4)},'confuser':{str(k):{'gt':denom[k],**{j:v for (i,j),v in conf.items() if i==k}} for k in (4,5,6)},'review_D00':sorted(review,key=lambda x:-x['score'])[:100]}

def feature_rows(r,visual=False):
    p=r['p']; n=len(p); w,h=r['w'],r['h']; wh=np.maximum(p[:,2:4]-p[:,:2],1); center=(p[:,2:4]+p[:,:2])/2; ov,_=overlaps(p[:,:4],p[:,:4]); same=p[:,5,None]==p[None,:,5]; higher=(p[None,:,4]>p[:,None,4]); np.fill_diagonal(ov,0)
    smax=lambda mask: np.max(np.where(mask,ov,0),axis=1,initial=0)
    x=np.column_stack([p[:,4],np.eye(4)[p[:,5].astype(int)],wh[:,0]/w,wh[:,1]/h,center[:,0]/w,center[:,1]/h,np.log(wh[:,0]/wh[:,1]),smax(same&higher),smax(~same&higher),smax(same),np.sum((ov>=.3)&same&higher,axis=1),np.sum(ov>=.3,axis=1),np.full(n,min(n,300)/300)])
    if visual:
        f=arr(r['features'],78); x=np.column_stack([x,f[:,10:]])
    return x

def train_rank(rows,confuser=False,visual=False):
    X=[];Y=[]
    for r in rows:
        p=r['p']; g=r['g'][r['g'][:,0]<4]; ov=overlaps(p[:,:4],g[:,1:])[0]; hits=matching(p,g,.5,ov)>=0
        if confuser:
            cf=r['g'][r['g'][:,0]>=4]; ioa=overlaps(p[:,:4],cf[:,1:])[1]; neg=(np.max(ioa,axis=1,initial=0)>=.5)&(np.max(ov,axis=1,initial=0)<.1)&(~hits)
        else:
            # All annotated-error types, including duplicates and localization. Empty-label negatives are excluded (weak labels).
            neg=(~hits)&bool(len(g))
        use=(hits|neg)&(p[:,4]>=.001)
        X.append(feature_rows(r,visual)[use]); Y.append(hits[use].astype(int))
    x=np.concatenate(X); y=np.concatenate(Y); counts=np.bincount(y,minlength=2)
    if min(counts)<30: return None,counts.tolist()
    clf=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=3,random_state=42); clf.fit(x,y); return clf,counts.tolist()

def geom_bucket(p):
    ratio=(p[2]-p[0])/max(1,p[3]-p[1]); return f'{int(p[5])}:{0 if ratio<.5 else 1 if ratio<2 else 2}'
def fit_geometry(rows):
    samples=collections.defaultdict(list)
    for r in rows:
        p=r['p'];g=r['g'][r['g'][:,0]<4]; a=matching(p,g,.3)
        for j,k in enumerate(a):
            if k<0 or p[j,4]<.05: continue
            b=p[j,:4]; t=g[k,1:]; bw=np.maximum(b[2:]-b[:2],1); tw=np.maximum(t[2:]-t[:2],1)
            dx=((t[:2]+t[2:])-(b[:2]+b[2:]))/2/bw; dw=np.log(tw/bw); v=np.r_[dx,dw]; samples[geom_bucket(p[j])].append(v); samples[str(int(p[j,5]))].append(v)
    return {k:np.clip(np.median(v,axis=0),[-.2,-.2,-.35,-.35],[.2,.2,.35,.35]).tolist() for k,v in samples.items() if len(v)>=30}

def transform(rows,geometry=None,blend=0.,clf=None,alpha=0.,visual=False,offsets=None,qcache=None):
    out=[]; qflat=None; pos=0
    if clf is not None:
        if qcache is not None:qflat=qcache
        else:
            x=np.concatenate([feature_rows(r,visual) for r in rows]); qflat=clf.predict_proba(x)[:,1] if len(x) else np.empty(0)
    for r in rows:
        p=r['p'].copy(); n=len(p)
        if qflat is not None: p[:,4]*=np.clip(qflat[pos:pos+n],.01,1)**alpha; pos+=n
        if offsets is not None: p[:,4]=1/(1+np.exp(-(np.log(np.clip(p[:,4],1e-9,1-1e-9)/np.clip(1-p[:,4],1e-9,1))+np.asarray(offsets)[p[:,5].astype(int)])))
        if geometry and blend:
            wh0=p[:,2:4]-p[:,:2]
            ratio=wh0[:,0]/np.maximum(1,wh0[:,1])
            bucket=np.where(ratio<.5,0,np.where(ratio<2,1,2))
            d=np.zeros((n,4))
            for c in range(4):
                for k in range(3):
                    d[(p[:,5]==c)&(bucket==k)]=geometry.get(f'{c}:{k}',geometry.get(str(c),[0]*4))
            d*=blend
            wh=np.maximum(wh0,1)
            center=(p[:,2:4]+p[:,:2])/2+d[:,:2]*wh
            wh*=np.exp(d[:,2:])
            p[:,:4]=np.clip(np.column_stack([center-wh/2,center+wh/2]),0,[r['w'],r['h'],r['w'],r['h']])
        out.append({**r,'p':p})
    return out

def grouping(rows):
    # Hamming<=4 pHash components (five disjoint bit bands); SHA duplicates also linked.
    parent=list(range(len(rows))); buckets=collections.defaultdict(list); seen={}
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    for i,r in enumerate(rows):
        if r['id'] in seen: union(i,seen[r['id']])
        seen[r['id']]=i; h=r.get('phash')
        if h is None: continue
        h=int(h); candidates=set()
        for b,(shift,bits) in enumerate(((0,13),(13,13),(26,13),(39,13),(52,12))):
            k=(b,(h>>shift)&((1<<bits)-1)); candidates.update(buckets[k]); buckets[k].append(i)
        for j in candidates:
            if (h^int(rows[j]['phash'])).bit_count()<=4: union(i,j)
    members=collections.defaultdict(list)
    for i in range(len(rows)): members[find(i)].append(i)
    keys={i:min(rows[j]['id'] for j in js) for i,js in members.items()}; return [keys[find(i)] for i in range(len(rows))]

def split_rdd(rows):
    groups=grouping(rows); sets=[[],[],[]]
    for r,g in zip(rows,groups):
        k=int(hashlib.sha256(g.encode()).hexdigest()[:8],16)%10; sets[0 if k<6 else 1 if k<8 else 2].append(r)
    return sets

def split_svrdd(rows):
    # Geographically separated fit, selection and calibration, with no cross-partition near-duplicate groups.
    by={'Chaoyang':0,'Fengtai':0,'Haidian':1,'Dongcheng':2,'Xicheng':3}; groups=grouping(rows); used=collections.defaultdict(set)
    for r,g in zip(rows,groups): used[g].add(by.get(r['region'],-1))
    sets=[[],[],[],[]]
    for r,g in zip(rows,groups):
        k=by.get(r['region'],-1)
        if k>=0 and len(used[g])==1: sets[k].append(r)
    return sets

def class_offsets(rows,target):
    pre=prepared(rows); h,s,c,_,ng=rank_arrays(pre); base=point(h,s,len(rows),ng.sum(),target)
    if not base:return None
    f=fixed(pre,base['threshold']); logit=lambda x: math.log(max(1e-6,x)/max(1e-6,1-x)); out=[]
    for i,k in enumerate(CLASSES):
        rr=f['per_class'][k]['recall']; q=point(h[c==i],s[c==i],len(rows),ng[i],min(.99,max(.001,.75*rr+.25*target))) if rr is not None else None
        out.append(float(np.clip(logit(base['threshold'])-logit(q['threshold']),-.5,.5)) if q else 0.)
    return out

def bootstrap(a,b,rows,reps=1000):
    # Cluster bootstrap at locked thresholds; not matched-recall bootstrap.
    x=np.asarray(a['per_image']); y=np.asarray(b['per_image']); groups=grouping(rows); idx=collections.defaultdict(list)
    for i,k in enumerate(groups): idx[k].append(i)
    v=np.asarray([[len(js),int((y[js,1]-x[js,1]).sum()),int((y[js,0]-x[js,0]).sum()),int(x[js,2].sum())] for js in idx.values()]); rng=np.random.default_rng(42); out=[]
    for _ in range(reps):
        z=v[rng.integers(0,len(v),len(v))].sum(0); out.append([z[1]/z[0],z[2]/max(1,z[3])])
    return {'groups':len(v),'delta_fppi_ci95':np.quantile(out,[.025,.975],axis=0)[:,0].tolist(),'delta_recall_ci95':np.quantile(out,[.025,.975],axis=0)[:,1].tolist()}

def load_rows(z,meta,records,lock):
    if meta['identity']!=identity(lock,meta['model'],records): raise ValueError('identity mismatch')
    rows=[]; h=hashlib.sha256()
    with z.open(meta['member']) as f:
        for i,line in enumerate(f):
            h.update(line); r=json.loads(line); rec=records[i]; validate_row(r,rec,meta['features']); path=rec['path']; region=path.split('/SVRDD_YOLO/',1)[1].split('/')[0] if '/SVRDD_YOLO/' in path else ''
            rows.append({'id':r['id'],'p':arr(r['pred'],6),'g':arr(r['gt'],5),'w':rec['width'],'h':rec['height'],'phash':rec.get('phash'),'region':region,**({'features':r['features']} if meta['features'] else {})})
    if len(rows)!=len(records) or h.hexdigest()!=meta['sha256']: raise ValueError('member hash/count mismatch')
    return rows

def run_lane(fit,sel,cal,test,model,lane,out):
    targets=(.5,.55) if lane=='RDD' else (.1,.2); target=targets[-1]; key=str(target); path=out/lane/model; path.mkdir(parents=True,exist_ok=True)
    if any(not x for x in (fit,sel,cal,test)): raise ValueError('empty partition')
    dump(path/'splits.json',{k:[r['id'] for r in v] for k,v in [('fit',fit),('selection',sel),('calibration',cal),('evaluation',test)]})
    base=metrics(sel,targets,True); basep=base[key]; geo=fit_geometry(fit); off=class_offsets(fit,target); models={}; counts={}; configs=[('raw',{})]
    if off: configs.append(('class_calibration',{'offsets':off}))
    configs.extend((f'box_{b}',{'geometry':geo,'blend':b}) for b in (.5,1.))
    modes=[('error_rank',False,False)] if lane=='RDD' else [('confuser_meta',True,False)]
    if lane=='SVRDD' and all('features' in r for r in fit): modes.append(('confuser_visual',True,True))
    for name,conf,vis in modes:
        clf,ct=train_rank(fit,conf,vis); counts[name]=ct
        if clf is None: continue
        models[name]=clf
        for a in (.25,.5):
            configs.append((f'{name}_{a}',{'clf':name,'alpha':a,'visual':vis}))
            if lane=='RDD': configs.append((f'box_rank_{a}',{'geometry':geo,'blend':1.,'clf':name,'alpha':a,'visual':vis}))
    def apply(rows,conf):
        d=dict(conf)
        if 'clf' in d:d['clf']=models[d['clf']]
        return transform(rows,**d)
    history=[]; best=None
    for name,cfg in configs:
        rr=sel if name=='raw' else apply(sel,cfg); m=base if name=='raw' else metrics(rr,targets); p=m[key]; gain=None if not p or not basep or not basep['fppi'] else 1-p['fppi']/basep['fppi']; guards=bool(p and basep and all(p['class_recall'][c] is not None and p['class_recall'][c]>=v-.02 for c,v in basep['class_recall'].items() if v is not None)); eligible=False
        if name!='raw' and gain is not None and gain>=.10 and guards and m['map50']>=base['map50']-.02:
            m=metrics(rr,targets,True); eligible=m['map5095']>=base['map5095']-.01
        rec={'name':name,'config':cfg,'metrics':m,'gain':gain,'class_guard':guards,'eligible':eligible};history.append(rec)
        if eligible and (best is None or gain>best['gain']):best=rec
        print(lane,model,name,'gain',gain,'eligible',eligible,flush=True)
    dump(path/'selection.json',{'candidates':history,'selected':best['name'] if best else 'raw','training_counts_neg_pos':counts,'rules':'selection only; FPPI gain >=10%, each class recall loss <=2pp, mAP50 loss <=2pp, mAP5095 loss <=1pp'})
    chosen=best['config'] if best else {}; name=best['name'] if best else 'raw'
    # Only raw and locked selected method evaluated on the held-out/historical evaluation set.
    result={}; fixed_raw=None
    for nm,cfg in [('raw',{}),('selected',chosen)]:
        cc=apply(cal,cfg); tt=apply(test,cfg); cm=metrics(cc,targets); threshold=cm[key]['threshold'] if cm[key] else None; tm=metrics(tt,targets,True); f=fixed(prepared(tt),threshold) if threshold is not None else None
        result[nm]={'calibration':cm,'evaluation':tm,'fixed':f,'taxonomy':taxonomy(tt,threshold) if threshold is not None else None}
        if nm=='raw':fixed_raw=f
        elif f and fixed_raw:result[nm]['paired_bootstrap']=bootstrap(fixed_raw,f,test)
    dump(path/'results.json',result)
    deploy={'method':name,'config':chosen,'threshold':result['selected']['fixed']['threshold'] if result['selected']['fixed'] else None,'lane':lane,'model':model,'historical':True,'imgsz':640,'score_floor':.001,'max_det':300}
    if 'clf' in chosen:
        joblib.dump(models[chosen['clf']],path/'rank.joblib'); deploy['classifier']='rank.joblib'
    dump(path/'inference_config.json',deploy)
    return {'model':model,'lane':lane,'selected':name,'raw':result['raw']['evaluation'][key],'selected_point':result['selected']['evaluation'][key],'raw_fixed':{k:v for k,v in result['raw']['fixed'].items() if k!='per_image'} if result['raw']['fixed'] else None,'selected_fixed':{k:v for k,v in result['selected']['fixed'].items() if k!='per_image'} if result['selected']['fixed'] else None}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--v2',required=True); ap.add_argument('--cache',required=True); ap.add_argument('--out',required=True); ap.add_argument('--models',nargs='+',default=list(MODELS),choices=MODELS); a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.v2) as v:lock,ds=manifests(v)
    summary=[]; errors={}
    with zipfile.ZipFile(a.cache) as z:
        idx=json.loads(z.read('index.json')); assert idx['v2_sha256']==filehash(a.v2),'V2 ZIP hash mismatch'; files=idx['files']
        for model in a.models:
            for lane,needed in [('RDD',('valid','test')),('SVRDD',('SVRDD',))]:
                try:
                    rr=[load_rows(z,files[f'{model}_{d}'],ds[d],lock) for d in needed]
                    if lane=='RDD':fit,sel,cal=split_rdd(rr[0]); test=rr[1]
                    else:fit,sel,cal,test=split_svrdd(rr[0])
                    # Source images already seen in historical benchmarking; no independent confirmation claim.
                    summary.append(run_lane(fit,sel,cal,test,model,lane,out))
                    cfgpath=out/lane/model/'inference_config.json'; cfg=json.loads(cfgpath.read_text()); cfg['model_sha256']=lock['weights'][model]; dump(cfgpath,cfg)
                except Exception as e:
                    import traceback; traceback.print_exc(); errors[f'{lane}/{model}']=str(e)
                dump(out/'summary.json',{'results':summary,'errors':errors,'historical':True,'scope':'cached detections only; no new inference; DB training overlap unresolved'})
    if not summary:raise SystemExit('No completed lanes')
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['lane','model','selected','raw_fppi','selected_fppi','raw_recall','selected_recall','raw_locked_fppi','selected_locked_fppi','raw_locked_recall','selected_locked_recall'])
        for x in summary:
            w.writerow([x['lane'],x['model'],x['selected']]+[(x[k] or {}).get(v) for k,v in [('raw','fppi'),('selected_point','fppi'),('raw','recall'),('selected_point','recall'),('raw_fixed','fppi'),('selected_fixed','fppi'),('raw_fixed','recall'),('selected_fixed','recall')]])
    # Paired comparisons at each model's independently locked operating threshold.
    pairs=[]; byid={r['sha256']:r for d in ('test','SVRDD') for r in ds[d]}
    for lane in ('RDD','SVRDD'):
        apath=out/lane/'A0'; ar=apath/'results.json'
        if not ar.exists() or not any(x['lane']==lane and x['model']=='A0' for x in summary): continue
        aa=json.loads(ar.read_text()); ids=json.loads((apath/'splits.json').read_text())['evaluation']; rows=[{'id':i,'phash':byid[i].get('phash')} for i in ids]
        for m in a.models:
            if m=='A0' or not any(x['lane']==lane and x['model']==m for x in summary): continue
            bp=out/lane/m; bb=json.loads((bp/'results.json').read_text()); bid=json.loads((bp/'splits.json').read_text())['evaluation']
            if ids!=bid: continue
            for k in ('raw','selected'):
                ax,bx=aa[k]['fixed'],bb[k]['fixed']
                if ax is None or bx is None:continue
                pairs.append({'lane':lane,'comparison':'A0 minus '+m,'variant':k,'delta_fppi':ax['fppi']-bx['fppi'],'delta_recall':ax['recall']-bx['recall'],'fp_reduction_relative':1-ax['fppi']/bx['fppi'] if bx['fppi'] else None,'ci95':bootstrap(bx,ax,rows),'caveat':'locked thresholds, not exactly matched recall; historical; DB training overlap unresolved; selected A0 visual branch may have unequal features'})
    dump(out/'paired_comparison.json',pairs)
    print('DONE',out,flush=True)
if __name__=='__main__':main()
