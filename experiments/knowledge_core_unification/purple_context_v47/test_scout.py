import math,unittest
from types import SimpleNamespace as S
from unittest.mock import patch
import torch
from run import ANGLE,scout_vectors,authorized_proposal,p46
class ScoutTest(unittest.TestCase):
    def setUp(self):
        self.q=torch.zeros(64);self.q[1]=1;self.r=torch.zeros(64);self.r[5]=1
    def test_repeat_exact_object(self):self.assertIs(scout_vectors(self.q,self.r,'repeat'),self.q)
    def test_matched_true_sham_geometry(self):
        t=scout_vectors(self.q,self.r,'context_scout');s=scout_vectors(self.q,self.r,'sham_scout')
        for x in (t,s):
            self.assertAlmostEqual(float(x.norm()),1.,places=6);self.assertAlmostEqual(float(x@self.q),math.cos(ANGLE),places=6)
        self.assertAlmostEqual(float(t@self.r),math.sin(ANGLE),places=6);self.assertEqual(float(s@self.r),0.)
    def test_invalid_finite_and_degenerate(self):
        for v in (self.q,torch.full((64,),float('nan'))):
            with self.assertRaises(RuntimeError):scout_vectors(self.q,v,'context_scout')
    def test_unknown_fact_never_scouts(self):
        with patch.object(p46,'evidence_state',return_value=('UNKNOWN','NOT_CHECKED')):self.assertEqual(authorized_proposal(None,None,None,self.q),(('UNKNOWN','NOT_CHECKED'),None))
    def test_qualified_unknown_edge_is_source_only_scout(self):
        p=object();q=S(source_scope=S(resolve_selected=lambda c,x:p if x is self.q else None,validate_current=lambda c,x:x is p))
        with patch.object(p46,'evidence_state',return_value=('QUALIFIED','UNKNOWN')):self.assertEqual(authorized_proposal(None,None,q,self.q),(('QUALIFIED','UNKNOWN'),p));self.assertEqual(authorized_proposal(None,None,q,self.q.clone()),(('STALE_PROPOSAL','NOT_CHECKED'),None))
    def test_refuted_edge_refuses(self):
        with patch.object(p46,'evidence_state',return_value=('QUALIFIED','REFUTED')):self.assertEqual(authorized_proposal(None,None,None,self.q),(('QUALIFIED','REFUTED'),None))
if __name__=='__main__':unittest.main()
