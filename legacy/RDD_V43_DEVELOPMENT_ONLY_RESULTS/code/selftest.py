import numpy as np
import core as o, packed as p
from develop import combine
r={'id':'x','p':np.array([[10,10,20,20,.9,0],[10,10,20,20,.8,0],[40,40,50,50,.7,1]],float),'g':np.array([[0,10,10,20,20],[5,40,40,50,50]],float),'w':100,'h':100,'region':'Haidian'}
d=p.pack([r]);assert d['y'].tolist()==[True,False,False];assert d['cf'][2]==1;assert d['iou'][2]==0
s=np.array([.1,.99,.2]);assert p.hits(d,s).tolist()==[False,True,False]
assert np.array_equal(o.feature_rows(r),o.feature_rows({**r,'g':np.empty((0,5))}))
q={'standard':np.array([.4,.5,.6])};assert np.allclose(combine(d,q,'raw',0),d['s']);assert np.isfinite(combine(d,q,'standard',1,[0,0,0,0])).all()
print('PASS one-to-one reranking, confuser IoA, prediction-only features, raw/finite scores')
