import hashlib,json,collections,math
from pathlib import Path
import numpy as np
from integrity import identity, validate_row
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

def class_offsets(rows,target):
    pre=prepared(rows); h,s,c,_,ng=rank_arrays(pre); base=point(h,s,len(rows),ng.sum(),target)
    if not base:return None
    f=fixed(pre,base['threshold']); logit=lambda x: math.log(max(1e-6,x)/max(1e-6,1-x)); out=[]
    for i,k in enumerate(CLASSES):
        rr=f['per_class'][k]['recall']; q=point(h[c==i],s[c==i],len(rows),ng[i],min(.99,max(.001,.75*rr+.25*target))) if rr is not None else None
        out.append(float(np.clip(logit(base['threshold'])-logit(q['threshold']),-.5,.5)) if q else 0.)
    return out

def load_rows(z,meta,records,lock):
    if meta['identity']!=identity(lock,meta['model'],records): raise ValueError('identity mismatch')
    rows=[]; h=hashlib.sha256()
    with z.open(meta['member']) as f:
        for i,line in enumerate(f):
            h.update(line); r=json.loads(line); rec=records[i]; validate_row(r,rec,meta['features']); path=rec['path']; region=path.split('/SVRDD_YOLO/',1)[1].split('/')[0] if '/SVRDD_YOLO/' in path else ''
            rows.append({'id':r['id'],'p':arr(r['pred'],6),'g':arr(r['gt'],5),'w':rec['width'],'h':rec['height'],'phash':rec.get('phash'),'region':region,**({'features':r['features']} if meta['features'] else {})})
    if len(rows)!=len(records) or h.hexdigest()!=meta['sha256']: raise ValueError('member hash/count mismatch')
    return rows
