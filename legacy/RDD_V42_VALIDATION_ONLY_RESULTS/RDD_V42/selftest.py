import numpy as np
import core as o
import packed as p
from develop import combine, candidates, guard
import json
from pathlib import Path

def main():
    # Two same-class boxes compete for a single GT; high-scoring one wins.
    r=dict(id='a',p=np.array([[0,0,20,20,.9,0],[0,0,20,20,.8,0],[60,60,70,70,.7,0]],float),g=np.array([[0,0,0,20,20]],float),w=100,h=100,phash=None,region='')
    d=p.pack([r]);assert p.hits(d,d['s']).tolist()==[True,False,False]
    s=np.array([.6,.95,.7]);assert p.hits(d,s).tolist()==[False,True,False]
    q=o.point(p.hits(d,s),s,1,1,1.);assert q['tp']==1 and q['fp']==0
    q=o.point(np.array([False,True]),np.array([.5,.5]),1,1,1.);assert q['fp']==1
    assert o.point(np.array([False]),np.array([.9]),1,1,.55) is None
    assert d['x'].shape==(3,16)
    r2={**r,'g':np.array([[0,60,60,70,70]],float)};assert np.array_equal(o.feature_rows(r),o.feature_rows(r2))
    v={'shared':np.array([1.,0.,-1.])};assert np.array_equal(combine(d,v,None,0.,False),d['s']);assert np.allclose(combine(d,v,'shared',.5,False),combine(d,v,'shared',.5,True))
    proto=json.loads(Path(__file__).with_name('protocol.json').read_text());assert len(list(candidates(proto)))==27
    print('PASS one-to-one rematching, ties, unreachable recall, 16D GT-free features, scoring and candidate count')
if __name__=='__main__':main()
