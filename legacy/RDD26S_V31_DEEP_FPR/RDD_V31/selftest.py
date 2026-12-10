import run,numpy as np
r=[{'gt':[[0,0,0,10,10]],'pred':[[0,0,10,10,.9,0],[20,20,30,30,.8,0]]},{'gt':[],'pred':[[0,0,10,10,.7,0]]}]
m=run.evaluate(r); assert m['0.55']['fppi']==0 and m['map50']==1
assert run.fixed(r,None,.75)['fp']==1
assert run.fixed(r,None,.65)['negative_alarm_rate']==1
assert run.match([[0,0,10,10,.9,1]],r[0]['gt']).sum()==0
assert run.match([[0,0,10,10,.9,0],[0,0,10,10,.8,0]],r[0]['gt']).tolist()==[True,False]
assert len(run.features(np.zeros((40,40,3),np.uint8),r[0]['pred'][0]))==78
assert run.evaluate([{'gt':r[0]['gt'],'pred':[]}])['0.55'] is None
assert run.boot(run.fixed(r,None,.75),run.fixed(r,None,.75))['delta_fppi_ci95']==[0.,0.]
print('PASS: synthetic metric, matching, no prediction, features, paired bootstrap tests')
from deep import Encoder,Head,mapping,labels,crop,fit,score,cols
import torch
assert mapping({0:'longitudinal_crack',1:'transverse_crack',2:'alligator_crack',3:'pothole'})=={0:0,1:1,2:2,3:3}
assert mapping({3:'D00',2:'D10',1:'D20',0:'D40'})=={3:0,2:1,1:2,0:3}
assert labels(r[0]).tolist()==[1,0]
torch.set_num_threads(2)
e=Encoder(False).eval()
with torch.no_grad(): assert e(torch.zeros(2,3,96,96,dtype=torch.uint8)).shape==(2,576)
x=np.random.default_rng(42).normal(size=(32,1162)).astype(np.float32); y=np.arange(32)%2
for mode in ['meta','object','context']:
 h=fit(x[:,cols(mode)],y,mode,True,'cpu',lambda:None)
 sc=score(h,x[:3],[(0,0),(0,1),(1,0)],r,mode,.5,'cpu'); assert len(sc)==2 and len(sc[0])==2 and np.isfinite(sc[0]).all()
print('PASS: class mapping, weak labels, encoder dimensions, head training and rescoring (synthetic, random encoder)')
