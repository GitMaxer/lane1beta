import unittest
import numpy as np
from ..purple_hkb_deep_law_jan01.histories import World
from ..purple_hkb_local_tt_jan01.test_patch import oracle
from ..purple_hkb_patch_bank_jan01.bank import Bank,ALL,fit_edit,Edit,levels
from ..purple_hkb_local_tt_jan01.patch import Block
from .policy import repack,detect,choose,PERIODIC
from .bench import PLAN,coeff
class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.w=World(276401);self.base=oracle(self.w.oracle_matrices);self.y=self.base.predict(ALL)
    def test_commuting_full_after_conditional_and_scope(self):
        from types import SimpleNamespace
        def edit(stage):
            _,b,mode=PLAN[stage];mask=b.mask(ALL);x=ALL[mask]
            y=np.array([coeff(self.w,SimpleNamespace(cell=t),mode)for t in x])
            return fit_edit(self.base,b,x,y,1)[0]
        conditional=edit(2);full=edit(1);scope=Edit(levels(PLAN[3][1]),-1,b"")
        bank=Bank(self.base,(conditional,scope,full));new=repack(bank)
        self.assertIsNotNone(new);self.assertEqual(len(new.edits),2)
        np.testing.assert_array_equal(new.predict(ALL),bank.predict(ALL))
        # A later full edit supersedes earlier scope exactly, no inactive
        # stale scope or recursive old model remains.
        _,b,_=PLAN[3];m=b.mask(ALL);restored=fit_edit(self.base,b,ALL[m],self.y[m],1)[0]
        recovered=Bank(bank.base,bank.edits+(restored,));c=repack(recovered)
        self.assertIsNotNone(c);self.assertEqual(len(c.edits),1)
        np.testing.assert_array_equal(c.predict(ALL),recovered.predict(ALL))
    def test_detect_add_remove_and_global_without_held(self):
        b=Block(((1,(0,)),));m=b.mask(ALL);x=ALL[~m];y=self.y[~m]
        self.assertEqual(detect(x,y,ALL,self.y),b)
        self.assertEqual(detect(ALL,self.y,x,y),b)
        self.assertEqual(detect(ALL,self.y,ALL,self.y+.01),Block(()))
    def test_strict_vs_tolerant_fixed_policy(self):
        laws={"flat-slice":object(),"full-warm":object()}
        metrics={"flat-slice":dict(domain_outside_exact=True,work=10,heap=3500),
                 "full-warm":dict(domain_outside_exact=False,work=100,heap=3000)}
        self.assertEqual(choose(laws,metrics,PERIODIC[0],"strict_local"),"flat-slice")
        self.assertEqual(choose(laws,metrics,PERIODIC[0],"periodic_exact"),"flat-slice")
        self.assertEqual(choose(laws,metrics,PERIODIC[0],"periodic_tolerant"),"full-warm")
        self.assertEqual(choose(laws,metrics,0,"periodic_tolerant"),"flat-slice")
        self.assertIsNone(choose({"full-warm":laws["full-warm"]},metrics,0,"periodic_tolerant"))
if __name__=="__main__":unittest.main()
