import os,unittest
from .benchmark_pessimistic_clarification import *
from .benchmark_pessimistic_clarification import _PrivateDepthState,_ISSUER
class BoundMath(unittest.TestCase):
    def test_exact_zero_success_upper(self):
        for n in (1,12,48):
            self.assertAlmostEqual(cp_upper(0,n,.05),1-.05**(1/n),places=10)
        self.assertEqual(cp_upper(0,0,.05),1.)
        self.assertGreater(cp_upper(1,48,.05),cp_upper(0,48,.05))
    def test_group_not_row_count_and_no_support(self):
        c=SimpleNamespace(owner=1)
        repeated=[(c,{'shadow_half':{'work':100,'feedback':((0,0),0,.8)}})]*1000
        policy,d,_,_=learn(repeated)
        self.assertEqual(d['(0, 0)']['owner_groups'],1);self.assertEqual(policy,frozenset())
@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class ActualBound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_analytical_lower_bound_never_above_actual_oracle(self):
        for g,f in enumerate(FAMILIES+HELD):
            c=make(self.h,367101,f,g,65536,'fit');state=_PrivateDepthState(_ISSUER,self.b,SimpleNamespace(qcase=(c.w,c.i,c.nav,c.menu,c.n)))
            z=state.advance(DepthOffer(c.depth,'greedy',32768))
            self.assertTrue(z.qualified,z.reason)
            bound,w=equivalence_lower_bound(state,65536-z.work)
            self.assertLessEqual(bound,c.truth);self.assertGreaterEqual(bound,1)
            lo,lw=equivalence_lower_bound(state,1);self.assertEqual(lo,0);self.assertLessEqual(lw,1)
    def test_actual_static_and_shadow_caps(self):
        for g,f in enumerate(('trap','same','mixed')):
            c=make(self.h,367102,f,g,32768,'fit')
            for z in (one(self.b,c,'bounded_exact'),one(self.b,c,'greedy'),cascade(self.b,c),cascade(self.b,c,analytic=True,shadow=True)):
                self.assertLessEqual(z['work'],c.cap);self.assertTrue(not z['accepted'] or z['qualified'])
    def test_same_signature_proven_impossible_no_fake_success(self):
        c=make(self.h,367103,'same',0,65536,'fit');z=cascade(self.b,c,analytic=True,shadow=True)
        self.assertEqual(c.truth,c.n);self.assertTrue(z['qualified']);self.assertFalse(z['accepted']);self.assertIsNone(z['feedback'])
if __name__=='__main__':unittest.main()
