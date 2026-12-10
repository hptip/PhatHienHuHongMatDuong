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
