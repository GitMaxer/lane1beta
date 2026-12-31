import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from ..y338.gateway import CurrentM
from .gateway import MonotoneCurrentM
class Tests(unittest.TestCase):
    def test_versioned_source_lifecycle(self):
        w=world(36491,4);m=HKB.acquire(w.body,('sense',),width=256,seed=11)
        a=MonotoneCurrentM(m,'owner',width=4,stride=1);b=CurrentM(m,'owner',width=4,stride=1)
        self.assertNotEqual(a.root,b.root)
        ss=list(w.states);keys=[(*HOME,'sense','agent',s,'patient') for s in ss]
        rows=[np.eye(4)[0],np.array([.6,.8,0.,0.]),np.eye(4)[2]]
        for i,k in enumerate(keys[:3]):
            p,ps=qualified(m,k);a.admit(k,p,ps,i,'actual-'+str(i),rows[i],expected_root=a.root)
        plan=a.issue();w.body.revoke(w.receipts[ss[1]][0]);m=m.refresh();r=a.refresh(m)
        self.assertEqual(r['revoked_events'],1);self.assertEqual(r['prefix_reused'],1);self.assertEqual(r['replayed'],1)
        with self.assertRaises(ValueError):a.predict(keys[0],rows[0],plan)
        fresh=MonotoneCurrentM(m,'owner',width=4,stride=1)
        for i in (0,2):
            p,ps=qualified(m,keys[i]);fresh.admit(keys[i],p,ps,i,'actual-'+str(i),rows[i],expected_root=fresh.root)
        np.testing.assert_array_equal(a.state,fresh.state)
if __name__=='__main__':unittest.main()
