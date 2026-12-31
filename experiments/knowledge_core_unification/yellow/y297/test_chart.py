import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from .chart import Chart,Plan
class Tests(unittest.TestCase):
    def test_scoped_extension(self):
        w=world(92813,8);m=Memory.acquire(w.body,('sense',),width=256,seed=1);keys=[(*HOME,'sense','agent',s,'patient') for s in w.states]
        def obs(k,x):
            p,pins=qualified(m,k);return k,p,pins,'physical-fixture',x
        c=Chart(m,'owner','phase4',[obs(keys[0],np.eye(4)[:2])]);x=np.eye(4)
        for k in keys[1:3]:
            key,p,pins,physical,v=obs(k,np.eye(4)[2:]);c.admit(key,0,p,pins,physical,v,expected_root=c.root)
        plan=c.compile(expected_root=c.root);np.testing.assert_allclose(c.reconstruct(x,plan),x,atol=1e-12)
        a,b=c.encode(x,plan);np.testing.assert_array_equal(a,x@c.base)
        with self.assertRaises(ValueError):c.encode(x,Plan(plan.root,plan.generation,plan.epoch,plan.base,plan.innovation))
        w.body.revoke(w.receipts[keys[1][5]][0]);m=m.refresh();r=c.refresh(m);self.assertEqual(r,dict(base_valid=True,revoked=1))
        with self.assertRaises(ValueError):c.encode(x,plan)
        now=c.compile(expected_root=c.root);np.testing.assert_array_equal(c.encode(x,now)[0],a)
        before=c.root;w.body.revoke(w.receipts[keys[0][5]][0]);m=m.refresh();self.assertFalse(c.refresh(m)['base_valid']);self.assertNotEqual(c.root,before)
        with self.assertRaises(ValueError):c.compile(expected_root=c.root)
