import random,tempfile,collections
from PIL import Image
from common import *
from prepare import validate_boxes,yolo_boxes,approve_water,check_ready
from metrics import evaluate,point
from pipeline import schedule,gate,materialize
from eca import ECA,attach,ECAWrapper
import torch
from torch import nn
# pHash indexing exact vs brute force, including 4-bit neighbours and different exact SHA.
rng=random.Random(42);ix=Near();rr=[]
for i in range(300):
 h=rng.getrandbits(64);r={'sha256':str(i),'phash':h};rr.append(r);ix.add(r)
for r in rr[:40]:
 h=r['phash'];q={'sha256':'x','phash':h^sum(1<<i for i in rng.sample(range(64),4))};assert {x['sha256'] for x in ix.find(q)}=={x['sha256'] for x in rr if (x['phash']^q['phash']).bit_count()<=4}
print('PASS exact Hamming radius search')
# Real historical manifests: inspect only labels/IDs, no held-out predictions.
base=rows(ROOT/'plan/base.jsonl');supp=rows(ROOT/'plan/supplement_candidates.jsonl');ix=Near()
for r in base+supp:
 validate_boxes(r);assert not any(x['role']!=r['role'] for x in ix.find(r));ix.add(r)
assert len(base)==38385 and len(supp)==8528;assert sha(ROOT/'weights/A0.pt')==read(ROOT/'plan/weights.json')['A0'];assert all(r['role']=='train' and r['source']=='SVRDD' for r in supp if r.get('hard',0)>0)
print('PASS real manifest boxes, split IDs, SHA/pHash, A0 hash, hard-negative train-only')
# Real readiness must fail before unverified water data can train.
with tempfile.TemporaryDirectory() as td:
 p=Path(td);approved=approve_water(supp,ROOT/'plan/water_review.csv');assert len(approved)==7903;assert not check_ready(base+approved,p/'ready.json');print('PASS real missing water data blocks GPU training')
 # Synthetic materialization: all target labels retained; water and patch excluded from 4-class YOLO, wet mapped D40.
 im=p/'source.jpg';Image.new('RGB',(100,100)).save(im);r=dict(file=str(im),sha256=sha(im),width=100,height=100,boxes=[[0,5,5,15,15],[5,20,20,40,40],[7,50,50,70,70],[8,75,75,90,90]])
 data=materialize(p/'d',[r,r],[r]);labels=list((p/'d/labels/train').glob('*.txt'));assert len(labels)==2 and all([b[0] for b in yolo_boxes(f,100,100)]==[0,3] for f in labels);print('PASS YOLO mapping/repeated aliases')
 # Synthetic labels and matched results; duplicate box must count FP.
 pred=[[5,5,15,15,.95,0],[5,5,15,15,.94,0],[20,20,40,40,.8,0],[50,50,70,70,.7,3],[75,75,90,90,.6,3]];z=evaluate([r],[pred],(0,1,2,3),.5,.5);q=z['locked'];assert (q['tp'],q['fp'],q['patch_fp'],q['water_fp'],q['wet_tp'])==(2,3,1,1,1);assert point([.9,.9],[True,False],1,1,1)['fp']==1;print('PASS TP/FP, duplicates, score ties, confuser attribution, wet recall')
 assert evaluate([r],[[]],(0,1,2,3),.5,.5)['matched'] is None
 print('PASS unreachable recall')
 # Equal-budget training: E0 base replay, E1 all supplements, E2/3 identical hard replay and wet positives preserved.
 tr=[dict(source='RDD2022',sha256=str(i),boxes=[]) for i in range(20)]+[dict(source='S',sha256='x'+str(i),hard=1. if i==0 else 0.,boxes=[[7,0,0,10,10]]) for i in range(8)]+[dict(source='S',sha256='wet',boxes=[[8,0,0,10,10]])];s=schedule(tr,{});assert len({len(v) for v in s.values()})==1 and s['E2']==s['E3'] and sum(x['sha256']=='wet' for x in s['E2'])==1 and sum(x['sha256']=='x0' for x in s['E2'])>1;print('PASS equal training slots and hard replay; wet positives preserved')
# Module + synthetic head wiring; real Ultralytics integration unavailable locally.
class Fake(nn.Module):
 def __init__(self):super().__init__();self.model=nn.ModuleList([nn.Identity(),nn.Identity(),nn.Identity(),nn.Identity()]);self.model[-1].f=[0,1,2];self.stride=torch.tensor([8,16,32]);self.model[0].i=0;self.model[0].f=-1
f=Fake();assert attach(f)==0 and isinstance(f.model[0],ECAWrapper) and attach(f)==0;x=torch.randn(2,64,20,20,requires_grad=True);y=f.model[0](x);assert torch.equal(x,y);y.square().mean().backward();assert f.model[0].eca.conv.weight.grad.abs().sum()>0;assert sum(p.numel() for p in f.parameters())==3;print('PASS ECA identity, 3 parameters, gradient, mock P3 routing')
print('SELFTEST PASS (real image access, Ultralytics trainer, GPU, GUI display NOT TESTED)')
