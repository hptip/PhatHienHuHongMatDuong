"""Offline tests for the pure Python HNM core."""
import unittest
from collections import Counter
from core import score, weights, epoch_indices

class CoreTests(unittest.TestCase):
    def test_score(self):
        p=[(0,.9,[.1,.1,.2,.2]),(1,.8,[.1,.1,.2,.2]),(2,.7,[.7,.7,.8,.8]),(0,.1,[.4,.4,.5,.5])]
        s,n,r=score(p,[[2,.75,.75,.1,.1]])
        self.assertAlmostEqual(s,.9)
        self.assertEqual(n,1)
        self.assertEqual(r,{"duplicate":1,"near_target":1,"low_conf":1})
        self.assertEqual(score(p,[],True)[:2],(0,0))
    def test_weights(self):
        r=[dict(id=str(i),source="a",score=s) for i,s in enumerate([0,1,1,3])]
        w=weights(r)
        self.assertEqual(w["0"],1)
        self.assertEqual(w["1"],w["2"])
        self.assertEqual(w["3"],2)
    def test_sampler(self):
        src=["a"]*100+["b"]*50
        for weighted in (False,True):
            x=epoch_indices(src,[1,2]*75,42,3,weighted)
            self.assertEqual(x,epoch_indices(src,[1,2]*75,42,3,weighted))
            self.assertEqual(Counter(src[i] for i in x),{"a":100,"b":50})
if __name__=="__main__": unittest.main()
