import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from .store import Store
class Tests(unittest.TestCase):
    def test_dense_checkpoint_fallback_and_integrity(self):
        w=world(37091,6);m=HKB.acquire(w.body,('sense',),width=256,seed=11);g=Store(m,'owner',width=4,stride=1)
        ss=list(w.states);ks=[(*HOME,'sense','agent',s,'patient') for s in ss]
        X=[np.eye(4)[0],np.eye(4)[0],np.eye(4)[1],np.eye(4)[2]]
        for i,k in enumerate(ks[:4]):
            p,ps=qualified(m,k);g.admit(k,p,ps,i,'actual-'+str(i),X[i],expected_root=g.root)
        self.assertTrue(g._cp[2].dense);plan=g.issue();w.body.revoke(w.receipts[ss[3]][0]);m=m.refresh();r=g.refresh(m)
        self.assertEqual(r['prefix_reused'],3);self.assertEqual(r['replayed'],0)
        with self.assertRaises(ValueError):g.predict(ks[0],X[0],plan)
        fresh=Store(m,'owner',width=4,stride=1)
        for i,k in enumerate(ks[:3]):
            p,ps=qualified(m,k);fresh.admit(k,p,ps,i,'actual-'+str(i),X[i],expected_root=fresh.root)
        np.testing.assert_array_equal(g.state,fresh.state)
        cp=g._cp[2];cp.data.flags.writeable=True;cp.data[0,0]+=1
        with self.assertRaises(ValueError):g.issue()
    def test_wrong_proof_no_change(self):
        w=world(37092,4);m=HKB.acquire(w.body,('sense',),width=256,seed=11);g=Store(m,'owner',width=4,stride=1)
        k=(*HOME,'sense','agent',next(iter(w.states)),'patient');p,ps=qualified(m,k);r=g.root
        with self.assertRaises(ValueError):g.admit(k,'wrong',ps,1,'x',np.eye(4)[0],expected_root=r)
        self.assertEqual(r,g.root);np.testing.assert_array_equal(g.state,np.zeros((4,32)))
if __name__=='__main__':unittest.main()
