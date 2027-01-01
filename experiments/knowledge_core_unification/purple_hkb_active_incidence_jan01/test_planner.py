import unittest,itertools
import numpy as np
from ..purple_hkb_continuous_adapter_jan01.test_adapter import Lib as BaseLib
class Lib(BaseLib):n=1
from ..purple_hkb_continuous_adapter_jan01.fixture import choose
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_plucker_plane_jan01 import incidence as plane
from ..purple_hkb_plucker_line_jan01 import incidence as line
from .planner import compound,fit_only,select,select_directional
class Planner(unittest.TestCase):
    def test_compound_gram(self):
        L=np.random.default_rng(42).normal(size=(9,5))
        for r,w in ((1,line.wedge),(2,plane.wedge3)):
            C=np.asarray([w(*L[list(k)])for k in itertools.combinations(range(len(L)),r+1)])
            np.testing.assert_allclose(compound(L.T@L,r),C.T@C,atol=1e-10)
    def test_selection_only_observed_fit_and_metadata(self):
        lib=Lib();x,p,_=choose(list(map(tuple,all_cells(0))),24,53);x=np.array(x);p=np.array(p)
        for r,m in ((1,line),(2,plane)):
            theta=np.r_[np.random.default_rng(501+r).normal(size=8 if r==1 else 12)*.06,.31,-.42];cand=m.Candidate(0,2,(0,1)if r==1 else(0,1,2),theta.astype('<f8').tobytes(),5e-8);theta[:8 if r==1 else 12]/=max(1.,np.max(np.abs(m.predict(lib,cand,all_cells(0))-.5))/.31);cand=m.Candidate(0,2,cand.anchors,theta.astype('<f8').tobytes(),5e-8);y=m.predict(lib,cand,x)
            c,report=fit_only(lib,x,y,r,5e-8);self.assertIsNotNone(c,report)
            a=select(lib,c,x,y,p,8,r,'incidence',12);b=select(lib,c,x,y,p,8,r,'incidence',12)
            self.assertEqual(a['picked'],b['picked']);self.assertEqual(a['coordinate_digest'],b['coordinate_digest']);self.assertEqual(len(set(a['picked'])),8);self.assertTrue(set(a['picked'])<=set(map(tuple,p)))
            self.assertLess(a['steps'][-1]['proxy'],a['initial_proxy']['proxy'])
            self.assertEqual(a['state'],'proposed_evidence_not_issued')
            q=select_directional(lib,c,x,y,p,2,r,12,shortlist=2);self.assertEqual(len(set(q['picked'])),2);self.assertEqual(q['state'],'proposed_evidence_not_issued')
            for k in ('greedy','passive'):
                z=select(lib,c,x,y,p,8,r,k,12);self.assertEqual(len(set(z['picked'])),8)
    def test_capacity_and_no_proposal(self):
        lib=Lib();x=np.asarray(all_cells(0)[:16]);p=np.asarray(all_cells(0)[16:19]);y=np.random.default_rng(8).uniform(.1,.9,len(x));c,_=fit_only(lib,x,y,2,5e-8);self.assertIsNone(c)
        self.assertEqual(select(lib,c,x,y,p,4,2,'incidence',1)['state'],'infeasible_capacity')
        self.assertEqual(select(lib,c,x,y,p,2,2,'incidence',1)['state'],'no_fit_proposal')
        with self.assertRaises(AssertionError):select(lib,c,x,y,x[:2],1,2,'incidence',1)
if __name__=='__main__':unittest.main()
