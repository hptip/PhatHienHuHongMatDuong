"""Pure Python HNM scoring and reproducible source-quota sampling."""
import math
import random
from collections import defaultdict

def overlap(a,b):
    # xyxy normalized coordinates
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1])
    bb=(b[2]-b[0])*(b[3]-b[1])
    return inter/max(aa+bb-inter,1e-12),inter/max(aa,1e-12),inter/max(bb,1e-12)

def valid_box(b):
    return len(b)==4 and all(math.isfinite(x) for x in b) and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1

def score(predictions, labels, suspect_missing=False):
    """Predictions: (mapped class, confidence, normalized xyxy).
    Labels: YOLO normalized class,cx,cy,w,h.
    Missing-label suspects must be supplied by upstream audit.
    """
    gt=[]
    for c,x,y,w,h in labels:
        b=(max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2))
        if not valid_box(b): raise ValueError("Invalid GT")
        gt.append(b)
    kept=[]
    reasons=defaultdict(int)
    for c,p,b in sorted(predictions,key=lambda x:-x[1]):
        if c not in (0,1,2) or not math.isfinite(p) or not 0<=p<=1 or not valid_box(b):
            raise ValueError("Invalid prediction")
        if p<.25: reasons["low_conf"]+=1; continue
        if suspect_missing: reasons["suspect_missing"]+=1; continue
        if any(i>=.1 or a>=.5 or z>=.5 for i,a,z in (overlap(b,g) for g in gt)):
            reasons["near_target"]+=1; continue
        if any(overlap(b,k[2])[0]>=.5 for k in kept):
            reasons["duplicate"]+=1; continue
        kept.append((c,p,b))
    return sum(p for c,p,b in kept),len(kept),dict(reasons)

def weights(records):
    """Records: unique id, source, score. Positive midrank percentile per source."""
    groups=defaultdict(list)
    out={}
    for r in records:
        k=r["id"]; s=float(r["score"])
        if k in out or not math.isfinite(s) or s<0: raise ValueError("Invalid score/id")
        out[k]=1.
        if s>0: groups[r["source"]].append((s,k))
    for group in groups.values():
        group.sort()
        i=0
        while i<len(group):
            j=i+1
            while j<len(group) and group[j][0]==group[i][0]: j+=1
            w=1+(i+1+j)/(2*len(group))
            for _,k in group[i:j]: out[k]=w
            i=j
    return out

def epoch_indices(sources, image_weights, seed, epoch, weighted):
    """Replacement sampling in both arms; exact source quotas; same epoch length."""
    if len(sources)!=len(image_weights): raise ValueError("Length mismatch")
    groups=defaultdict(list)
    for i,s in enumerate(sources): groups[s].append(i)
    rng=random.Random(seed+1000003*epoch)
    result=[]
    for s,ids in sorted(groups.items()):
        w=[image_weights[i] if weighted else 1. for i in ids]
        if any(not math.isfinite(x) or not 1<=x<=2 for x in w): raise ValueError("Invalid weight")
        result.extend(rng.choices(ids,weights=w,k=len(ids)))
    rng.shuffle(result)
    return result
