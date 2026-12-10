import numpy as np
import run45 as v, core as o, packed as p
r={'id':'sample','p':np.array([[0.,0.,10.,10.,.8,0.],[0.,0.,10.,10.,.7,0.],[10.,10.,20.,20.,.2,1.]]),'g':np.array([[0.,0.,0.,10.,10.]]),'w':20,'h':20,'region':''}
a=v.feat(r);b=v.feat({**r,'g':np.empty((0,5))});assert a.shape==(3,60) and np.array_equal(a,b);assert v.feat({**r,'p':np.empty((0,6))}).shape==(0,60)
d=p.pack([r]);assert p.hits(d,d['s']).tolist()==[True,False,False];assert p.hits(d,np.array([.6,.9,.2])).tolist()==[False,True,False]
z=np.array([[.1,0,0,0],[0,0,0,0],[.6,.6,.6,.6]]);c=v.corrected([r],d,z,.5)[0]['p'];assert np.all(c[:,:4]>=0) and np.all(c[:,:4]<=20);assert np.array_equal(c[:,4:],r['p'][:,4:]);assert np.all(c[:,2:4]>=c[:,:2]);assert np.allclose(c,v.corrected([{**r,'g':np.empty((0,5))}],d,z,.5)[0]['p']);print('PASS 60-D feature shape, ground-truth independence, one-to-one matching, score reordering, coordinate bounds and unchanged class/confidence')
