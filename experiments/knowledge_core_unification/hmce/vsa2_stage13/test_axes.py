import unittest
from .axes import accepts,choose_policy,PRI,FAMILIES

class CrossLens(unittest.TestCase):
    def active(self,stock=(),hmt=()):
        d={k:() for k in PRI};d['stock_hybrid']=stock;d['hmt_hybrid']=hmt
        return d
    def test_all_axis_source_texts_unique(self):
        from .axes import rows,UNKNOWN,PAIRS,TEXT,FRESH_UNKNOWN,NEW,NEW_UNKNOWN
        texts=[t for i,j,p,t in rows()]+[t for a,b in PAIRS for t in (a,b)]+list(TEXT)+list(UNKNOWN)+list(FRESH_UNKNOWN)+list(NEW)+list(NEW_UNKNOWN)
        self.assertEqual(len(texts),608);self.assertEqual(len(set(texts)),608)
    def test_conflict_veto(self):
        a=self.active((2,),(3,))
        self.assertTrue(accepts(2,('stock_hybrid',),a))
        self.assertFalse(accepts(2,('stock_hybrid',),a,True))
        self.assertFalse(accepts(2,('stock_hybrid','hmt_hybrid'),a))
        b=self.active((2,),(2,));self.assertTrue(accepts(2,('stock_hybrid','hmt_hybrid'),b))
    def test_separate_calibration(self):
        opts=[('stock_hybrid',),('stock_hybrid','hmt_hybrid')]
        a=self.active((2,),(2,));b=self.active((2,),())
        p,s=choose_policy([(2,a),(-1,b)],opts,guard=True)
        self.assertEqual(p,{2:('stock_hybrid','hmt_hybrid')});self.assertEqual(s,{2:1})
        p,s=choose_policy([(2,a),(-1,a)],opts,guard=True)
        self.assertEqual(p,{})
class ObserverAudit(unittest.TestCase):
    def test_observer_unknown_veto(self):
        from .observability import thresholds,admit,target
        y=target('factor11:0:1:0:2');self.assertEqual(y,(0,1,0,2))
        o=target('held_unknown:3');self.assertEqual(o,(-1,)*4)
        z=[(j,.8,.2) for j in y];th=thresholds([z,z],[y,o]);self.assertEqual(admit(z,th),[-1]*4)
        th=thresholds([z],[y]);self.assertEqual(admit(z,th),list(y))
    def test_canonical_zone_order(self):
        from .audit import paired
        from .observability import features
        import numpy as np
        a=dict(zone=0,x=[1],branch=[[1,2,3,4,5,6,7]],plateau=[0],prediction=[1]);b=dict(zone=1,x=[2],branch=[[7,6,5,4,3,2,1]],plateau=[0],prediction=[2])
        es=[dict(tick=i,dend=[a,b],mesh=[1],spikes=[0],final=[0],raw=[0]) for i in range(4)]
        alt=[{**e,'dend':[b,a]} for e in es]
        v=paired(es,alt);self.assertEqual(v['matched_zone_events'],8);self.assertEqual(v['branch'],0.)
        for k,z in features(es).items():np.testing.assert_array_equal(z,features(alt)[k])
        self.assertFalse(np.array_equal(features(es,'native')['raw_branch'],features(alt,'native')['raw_branch']))
    def test_paired_distance_strict_shape(self):
        from .audit import squared_distance
        self.assertEqual(squared_distance([[1,2]],[[2,4]]),5.)
        with self.assertRaises(ValueError):squared_distance([1,2],[1])

if __name__=='__main__':unittest.main()
