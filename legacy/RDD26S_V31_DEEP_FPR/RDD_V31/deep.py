import numpy as np, cv2, torch, time
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from run import iou, save

def mapping(names):
    aliases={'d00':0,'d10':1,'d20':2,'d40':3,'longitudinal_crack':0,'transverse_crack':1,'alligator_crack':2,'pothole':3}
    m={int(k):aliases[str(v).lower().strip().replace(' ','_')] for k,v in names.items() if str(v).lower().strip().replace(' ','_') in aliases}
    if len(names)!=4 or len(m)!=4 or set(m.values())!=set(range(4)): raise ValueError(f'Unverified class mapping {names}')
    return m

def crop(im,p,scale):
    h,w=im.shape[:2]; x,y,X,Y=p[:4]; cx=(x+X)/2; cy=(y+Y)/2; bw=max(1,X-x)*scale; bh=max(1,Y-y)*scale
    a=max(0,min(w-1,int(cx-bw/2))); b=max(0,min(h-1,int(cy-bh/2))); c=max(a+1,min(w,int(np.ceil(cx+bw/2)))); d=max(b+1,min(h,int(np.ceil(cy+bh/2))))
    return cv2.resize(im[b:d,a:c],(96,96))[:,:,::-1].copy()

def labels(r):
    g=np.asarray(r['gt'],float).reshape(-1,5); out=[]
    for p in r['pred']:
        ov=iou(np.asarray(p[:4]),g[:,1:]); same=ov[g[:,0]==p[5]]; s=np.max(same,initial=0); a=np.max(ov,initial=0)
        # Ambiguous localization and unlabeled empty images are excluded.
        out.append(1 if s>=.5 else 0 if len(g) and a<.1 and p[4]>=.05 else -1)
    return np.asarray(out)

class Encoder(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__(); m=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None); self.features=m.features; self.pool=m.avgpool
    def forward(self,x):
        x=x.float()/255; x=(x-torch.tensor([.485,.456,.406],device=x.device)[None,:,None,None])/torch.tensor([.229,.224,.225],device=x.device)[None,:,None,None]; return self.pool(self.features(x)).flatten(1)

class Head(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,128),nn.LayerNorm(128),nn.Hardswish(),nn.Dropout(.15),nn.Linear(128,1))
    def forward(self,x): return self.net(x).flatten()

def encode(rows,records,path,enc,budget,device,train=False):
    xs=[]; ys=[]; indices=[]; enc.eval()
    with torch.inference_mode():
        for i,(r,rec) in enumerate(zip(rows,records)):
            budget(); assert r['id']==rec['sha256']; y=labels(r) if train else np.full(len(r['pred']),-1); idx=np.flatnonzero(y>=0) if train else np.arange(len(y));
            if not len(idx): continue
            im=cv2.imread(str(path(rec))); assert im is not None
            for jj in range(0,len(idx),64):
                ids=idx[jj:jj+64]; pp=[r['pred'][j] for j in ids]; crops=np.stack([crop(im,p,s) for s in (1,1.8) for p in pp]); t=torch.from_numpy(crops).permute(0,3,1,2).to(device); e=enc(t).cpu().numpy(); n=len(pp); meta=np.asarray([r['features'][j][:10] for j in ids],np.float32); xs.append(np.concatenate([meta,e[:n],e[n:]],1)); ys.extend(y[ids]); indices.extend((i,int(j)) for j in ids)
    return np.concatenate(xs).astype(np.float32) if xs else np.empty((0,1162),np.float32),np.asarray(ys),indices

def fit(x,y,mode,balanced,device,budget):
    torch.manual_seed(42); model=Head(x.shape[1]).to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001); X=torch.from_numpy(x).to(device); Y=torch.from_numpy(y.astype(np.float32)).to(device); weights=torch.tensor((y==0).sum()/max(1,(y==1).sum()),device=device) if balanced else None; loss=nn.BCEWithLogitsLoss(pos_weight=weights); gen=torch.Generator().manual_seed(42)
    for ep in range(12):
        budget(); model.train()
        for j in torch.randperm(len(y),generator=gen).split(512):
            opt.zero_grad(); l=loss(model(X[j]),Y[j]); l.backward(); opt.step()
    return model.eval()

def cols(mode): return slice(0,10 if mode=='meta' else 586 if mode=='object' else 1162)
def score(model,x,idx,rows,mode,alpha,device):
    with torch.inference_mode(): q=torch.cat([model(torch.from_numpy(a[:,cols(mode)]).to(device)).sigmoid().cpu() for a in np.array_split(x,max(1,int(np.ceil(len(x)/2048))))]).numpy() if len(x) else np.empty(0)
    out=[np.array([p[4] for p in r['pred']],float) for r in rows]
    for (i,j),v in zip(idx,q): out[i][j]*=max(.01,float(v))**alpha
    return out
