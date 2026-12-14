"""Pure Python detection metrics, independent of GPU."""
def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.

def curve(images, threshold=.5, cls=None):
    # images: list of {gt: [[class,x1,y1,x2,y2]], pred: [[class,confidence,x1,y1,x2,y2]]}
    gt=[[g for g in im["gt"] if cls is None or g[0]==cls] for im in images]
    n=sum(map(len,gt))
    predictions=sorted([(p[1],i,j,p) for i,im in enumerate(images) for j,p in enumerate(im["pred"]) if cls is None or p[0]==cls],key=lambda x:(-x[0],x[1],x[2]))
    used=set()
    tp=fp=0
    points=[]
    for k,(conf,i,j,p) in enumerate(predictions):
        matches=[(iou(p[2:],g[1:]),q) for q,g in enumerate(gt[i]) if g[0]==p[0] and (i,q) not in used]
        best=max(matches,default=(0,-1))
        if best[0]>=threshold:
            used.add((i,best[1]));tp+=1
        else: fp+=1
        if k+1==len(predictions) or predictions[k+1][0]!=conf:
            points.append(dict(conf=conf,tp=tp,fp=fp,recall=tp/n if n else None,precision=tp/(tp+fp),fppi=fp/len(images)))
    return points,n

def at_recall(points,target):
    return next((p for p in points if p["recall"] is not None and p["recall"]>=target),None)

def ap101(points,n):
    if not n:return None
    return sum(max((p["precision"] for p in points if p["recall"]>=r/100),default=0) for r in range(101))/101

def selftest():
    images=[{"gt":[[0,0,0,1,1]],"pred":[[0,.9,0,0,1,1],[0,.8,0,0,1,1]]},{"gt":[],"pred":[[0,.7,0,0,1,1]]}]
    p,n=curve(images)
    assert n==1 and p[-1]["tp"]==1 and p[-1]["fp"]==2
    assert at_recall(p,.55)["fp"]==0 and ap101(p,n)==1
    assert curve(images,cls=2)[1]==0
if __name__=="__main__":
    selftest()
    print("PASS: metric synthetic checks")
