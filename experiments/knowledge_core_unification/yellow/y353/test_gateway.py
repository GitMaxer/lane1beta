import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from experiments.knowledge_core_unification.hkb.bound_world import report
from ..y286.bridge import qualified
from ..y338.gateway import CurrentM
from ..y340.relation import world,key,BPLACE
from .gateway import BatchChart
class TestBatchGateway(unittest.TestCase):
    def test_batch_refuses_bad_peer_and_stale(self):
        body,_,anchors,subjects,_,states=world(35301);m=HKB.acquire(body,('sense',),width=256,seed=12);base=CurrentM(m,'owner');X=np.eye(256);pairs=subjects[:8];held=subjects[8]
        for i,s in enumerate([*pairs,held]):
            a=key(s,'A');p,pins=qualified(m,a);base.admit(a,p,pins,i,f'e-{i}',X[i],expected_root=base.root)
        g=BatchChart(m,base)
        for i,s in enumerate(pairs):
            a,b=key(s,'A'),key(s,'B');ap,apins=qualified(m,a);bp,bpins=qualified(m,b)
            g.admit(a,b,ap,bp,apins,bpins,f'p-{i}',np.stack([X[i],X[i]]),np.stack([X[i],X[i]]),expected_root=g.root)
        a,b=key(held,'A'),key(held,'B');bp,bpins=qualified(m,b);r=(a,b,X[8],bp,bpins,'held-physical');plan=g.issue()
        y=g.predict(a,b,X[8],plan,capture_proof=bp,capture_pins=bpins,physical_pin='held-physical')
        out=g.predict_many([r,r],plan);np.testing.assert_allclose(out,np.stack([y,y]),atol=1e-12);self.assertFalse(out.flags.writeable)
        with self.assertRaises(ValueError):g.predict_many([r,(a,b,X[8],'bad',bpins,'held')],plan)
        with self.assertRaises(ValueError):g.predict_many([r,(a,b,X[200],bp,bpins,'held')],plan)
        body.write(report('obs-B-'+held,'red',held,states[held,'B'],revision=1,place=BPLACE),expected_prior=0)
        with self.assertRaises(ValueError):g.predict_many([r],plan)
        m=m.refresh();g.refresh(m)
        with self.assertRaises(ValueError):g.predict_many([r],g.issue())
if __name__=='__main__':unittest.main()
