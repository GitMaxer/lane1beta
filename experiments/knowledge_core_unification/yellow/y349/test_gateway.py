import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from experiments.knowledge_core_unification.hkb.bound_world import report
from ..y286.bridge import qualified
from ..y338.gateway import CurrentM
from ..y340.relation import world,key,BPLACE
from .gateway import Chart
class TestChart(unittest.TestCase):
    def test_revision_and_base_rebind(self):
        body,_,anchors,subjects,_,states=world(34901);m=HKB.acquire(body,('sense',),width=256,seed=12);base=CurrentM(m,'owner')
        X=np.eye(256);pairs=subjects[:8];held=subjects[8];s0=subjects[9]
        for i,s in enumerate([*pairs,held]):
            a=key(s,'A');p,pins=qualified(m,a);base.admit(a,p,pins,i,f'event-{i}',X[i],expected_root=base.root)
        g=Chart(m,base)
        for i,s in enumerate(pairs):
            a,b=key(s,'A'),key(s,'B');ap,apins=qualified(m,a);bp,bpins=qualified(m,b)
            g.admit(a,b,ap,bp,apins,bpins,f'pair-{i}',np.stack([X[i],X[i]]),np.stack([X[i],X[i]]),expected_root=g.root)
        plan=g.issue();a,b=key(held,'A'),key(held,'B');bp,bpins=qualified(m,b)
        def pred(plan):return g.predict(a,b,X[8],plan,capture_proof=bp,capture_pins=bpins,physical_pin='held-physical')
        y=pred(plan)
        # New actual A acquisition invalidates old chart plan but is rebindable.
        k=key(s0,'A');p,pins=qualified(m,k);base.admit(k,p,pins,9,'new-event',X[9],expected_root=base.root)
        with self.assertRaises(ValueError):pred(plan)
        rr=g.refresh(m);self.assertEqual(rr['retained_pairs'],8);plan=g.issue();np.testing.assert_allclose(pred(plan),y,atol=1e-12)
        # Same-value B source revision invalidates previously captured query receipt.
        body.write(report('obs-B-'+held,'red',held,states[held,'B'],revision=1,place=BPLACE),expected_prior=0);m=m.refresh();rr=g.refresh(m);self.assertTrue(rr['identified'])
        with self.assertRaises(ValueError):pred(g.issue())
        # Corrupt chart commitment, fail closed.
        g._delta.flags.writeable=True;g._delta[0]+=1
        with self.assertRaises(ValueError):g.issue()
    def test_invalid_key_scope(self):
        with self.assertRaises(ValueError):Chart._keys(key('x','A'),key('y','B'))
if __name__=='__main__':unittest.main()
