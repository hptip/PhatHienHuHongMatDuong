import numpy as np
import core as o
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
