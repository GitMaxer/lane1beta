import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from .gateway import CurrentM
class Tests(unittest.TestCase):
    def test_exact_refresh_and_stale(self):
        w=world(33891,6);m=HKB.acquire(w.body,('sense',),width=256,seed=11);g=CurrentM(m,'owner',width=8,stride=2);names=list(w.states);keys=[(*HOME,'sense','agent',s,'patient') for s in names];x=np.eye(8)
        for i,k in enumerate(keys[:4]):
            p,pins=qualified(m,k);g.admit(k,p,pins,i,f'event-{i}',x[i],expected_root=g.root)
        A=g.state;plan=g.issue();pred=g.predict(keys[0],x[0],plan)
        # unrelated source revision: no operator replay
        s=names[5];w.body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0)
        with self.assertRaises(ValueError):g.predict(keys[0],x[0],plan)
        with self.assertRaises(ValueError):_ = g.state
        m=m.refresh();delta=g.refresh(m);self.assertEqual(delta['replayed'],0);np.testing.assert_array_equal(g.state,A)
        with self.assertRaises(ValueError):g.predict(keys[0],x[0],plan)
        plan=g.issue();np.testing.assert_array_equal(g.predict(keys[0],x[0],plan),pred)
        w.body.revoke(w.receipts[names[2]][0]);m=m.refresh();delta=g.refresh(m);self.assertEqual(delta['revoked_events'],1);self.assertEqual(delta['prefix_reused'],2);self.assertEqual(delta['replayed'],1)
        fresh=CurrentM(m,'owner',width=8,stride=2)
        for i in (0,1,3):
            p,pins=qualified(m,keys[i]);fresh.admit(keys[i],p,pins,i,f'event-{i}',x[i],expected_root=fresh.root)
        np.testing.assert_array_equal(g.state,fresh.state);plan=g.issue()
        with self.assertRaises(ValueError):g.predict(keys[2],x[2],plan)
        p,pins=qualified(m,keys[0]);root=g.root
        for kwargs in (dict(tick=1,physical='new'),dict(tick=4,physical='event-2')):
            with self.assertRaises(ValueError):g.admit(keys[0],p,pins,kwargs['tick'],kwargs['physical'],x[0],expected_root=root)
        self.assertEqual(root,g.root)
        # Changed same-value source pins invalidate both old proof and event authority.
        s=names[1];p0,pins0=qualified(m,keys[1]);w.body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0);m=m.refresh();p1,pins1=qualified(m,keys[1]);self.assertNotEqual(p0,p1)
        rr=g.refresh(m);self.assertEqual(rr['revoked_events'],1)
        with self.assertRaises(ValueError):g.admit(keys[1],p0,pins0,5,'new',x[1],expected_root=g.root)
        g.admit(keys[1],p1,pins1,5,'new',x[1],expected_root=g.root)
        self.assertTrue(np.isfinite(g.predict(keys[1],x[1],g.issue())).all())
    def test_integrity(self):
        w=world(33892,4);m=HKB.acquire(w.body,('sense',));g=CurrentM(m,'owner',width=4);k=(*HOME,'sense','agent',next(iter(w.states)),'patient');p,pins=qualified(m,k);x=np.eye(4)[0]
        g.admit(k,p,pins,0,'physical',x,expected_root=g.root);g._M.flags.writeable=True;g._M[0,0]+=1
        with self.assertRaises(ValueError):g.issue()
if __name__=='__main__':unittest.main()
