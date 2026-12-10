"""Score-sorted one-to-one matching; explicit targets and confuser overlap."""
from common import *
def match(r,p,threshold=.5):
 g=np.asarray(target_boxes(r),float).reshape(-1,5);p=np.asarray(p,float).reshape(-1,6);m=np.full(len(p),-1,int);used=set();v=iou(p[:,:4],g[:,1:])
 for i in np.argsort(-p[:,4],kind='stable'):
  eligible=[j for j in range(len(g)) if j not in used and p[i,5]==g[j,0] and v[i,j]>=threshold]
  if eligible:j=max(eligible,key=lambda j:v[i,j]);used.add(j);m[i]=j
 return g,m

def point(scores,hits,n,ngt,recall):
 if not ngt or not len(scores):return None
 scores=np.asarray(scores);hits=np.asarray(hits);order=np.argsort(-scores,kind='stable');s=scores[order];h=hits[order];end=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1];tp=np.cumsum(h)[end];pos=np.flatnonzero(tp>=math.ceil(ngt*recall-1e-9))
 if not len(pos):return None
 j=pos[0];k=end[j];return {'threshold':float(s[k]),'tp':int(tp[j]),'fp':int(k+1-tp[j]),'recall':float(tp[j]/ngt),'fppi':float((k+1-tp[j])/n),'precision':float(tp[j]/(k+1))}
def ap(scores,hits,n):
 if not n:return None
 if not len(scores):return 0.
 s=np.asarray(scores);h=np.asarray(hits);o=np.argsort(-s,kind='stable');s=s[o];h=h[o];end=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1];tp=np.cumsum(h)[end];rec=tp/n;pr=tp/(end+1);pr=np.maximum.accumulate(pr[::-1])[::-1];i=np.searchsorted(rec,np.linspace(0,1,101),side='left');return float(np.mean(np.r_[pr,0][i]))
def evaluate(rr,pp,classes=(0,1,2,3),r_target=.55,threshold=None):
 gcount=np.zeros(4,int);sc=[];hs=[];cs=[];per=[];aplist=[];wet_total=0
 for r,p0 in zip(rr,pp):
  p=np.asarray(p0,float).reshape(-1,6);p=p[np.isin(p[:,5],classes)];g,m=match(r,p);gcount+=np.bincount(g[:,0].astype(int),minlength=4);sc.extend(p[:,4]);hs.extend(m>=0);cs.extend(p[:,5]);per.append((r,p,g,m));wet_total+=sum(b[0]==8 for b in r['boxes'])
 sc=np.asarray(sc);hs=np.asarray(hs,bool);cs=np.asarray(cs,int);ngt=int(gcount[list(classes)].sum());pt=point(sc,hs,len(rr),ngt,r_target)
 for t in np.arange(.5,1,.05):
  if t==.5:h=hs
  else:h=np.concatenate([match(r,p,t)[1]>=0 for r,p,_,_ in per]) if per else np.array([],bool)
  a=[ap(sc[cs==c],h[cs==c],gcount[c]) for c in classes if gcount[c]];aplist.append(float(np.mean(a)) if a else None)
 def fixed(th):
  if th is None:return None
  tp=fp=patch=water=wet=0;patch_images=water_images=patch_alarm=water_alarm=0;ct=np.zeros(4,int)
  for r,p,g,m in per:
   select=p[:,4]>=th;ok=(m>=0)&select;tp+=int(ok.sum());fp+=int((select&~ok).sum());ct+=np.bincount(p[ok,5].astype(int),minlength=4)
   # Wet GT correspondence follows the target_boxes order, where class 8 maps to 3.
   wet_ids=[j for j,b in enumerate([b for b in r['boxes'] if b[0] in (0,1,2,3,8)]) if b[0]==8];wet+=sum(int(j) in wet_ids for j in m[ok])
   c=np.asarray(r['boxes'],float).reshape(-1,5);q=p[select&(m<0)];gt=g[:,1:];bad=(iou(q[:,:4],gt).max(1)<.1) if len(q) and len(gt) else np.ones(len(q),bool)
   for typ,ids,allowed in [('patch',(5,6),(0,1,2)),('water',(7,),(3,))]:
    cb=c[np.isin(c[:,0],ids),1:];count=0
    if len(cb) and len(q):count=int((bad&np.isin(q[:,5],allowed)&(iou(q[:,:4],cb,True).max(1)>=.5)).sum())
    if typ=='patch':patch_images+=bool(len(cb));patch+=count;patch_alarm+=bool(count)
    else:water_images+=bool(len(cb));water+=count;water_alarm+=bool(count)
  return dict(threshold=float(th),tp=tp,fp=fp,recall=tp/ngt if ngt else None,precision=tp/(tp+fp) if tp+fp else 0.,fppi=fp/len(rr),class_recall=[float(ct[c]/gcount[c]) if gcount[c] and c in classes else None for c in range(4)],patch_fp=patch,patch_images=patch_images,patch_alarm_images=patch_alarm,water_fp=water,water_images=water_images,water_alarm_images=water_alarm,wet_tp=wet,wet_gt=wet_total,wet_recall=wet/wet_total if wet_total else None)
 return {'images':len(rr),'gt':gcount.tolist(),'map50':aplist[0],'map5095':float(np.mean(aplist)) if all(x is not None for x in aplist) else None,'matched':fixed(pt['threshold']) if pt else None,'locked':fixed(threshold),'max_recall':float(hs.sum()/ngt) if ngt else None}
