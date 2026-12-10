import numpy as np
import v44, packed as p, core as o
r={'id':'x','p':np.array([[10,10,20,20,.9,0],[10,10,20,20,.8,0],[40,40,50,50,.7,1]],float),'g':np.array([[0,10,10,20,20],[5,40,40,50,50]],float),'w':100,'h':100,'region':'Haidian'}
d=p.pack([r]);assert d['y'].tolist()==[True,False,False];assert d['cf'][2]==1
assert p.hits(d,np.array([.1,.99,.2])).tolist()==[False,True,False]
assert v44.metrics(d,d['s'])['common_fp'] is None
assert v44.anchors(d,d['s'])==[0.,0.,0.,0.]
assert np.array_equal(o.feature_rows(r),o.feature_rows({**r,'g':np.empty((0,5))}))
assert np.array_equal(v44.combine(d,{},'raw',0),d['s'])
print('PASS one-to-one matching, confuser IoA, unsupported class, fit-only anchor, no GT features, raw score parity')
