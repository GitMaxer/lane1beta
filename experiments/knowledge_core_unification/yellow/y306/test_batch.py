import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y276.bank import digest
from ..y291.qualified_archive import Archive
from ..y297.chart import Chart
from ..y305.gateway import Ticket
from .batch import BatchGateway
class Tests(unittest.TestCase):
    def test_batch_current_and_exact(self):
        w=world(93891,8);m=Memory.acquire(w.body,('sense',),width=256,seed=1);keys=[(*HOME,'sense','agent',s,'patient') for s in w.states]
        W=np.random.default_rng(42).normal(size=(128,256)).astype('<f4');owner='native';encoder=digest(W.tobytes())
        def obs(k,x):
            p,pins=qualified(m,k);return k,p,pins,'physical',x
        early=[obs(keys[0],np.eye(128)[:2])];chart=Chart(m,owner,'phase',early)
        for k in keys[1:3]:
            q,p,pins,phys,x=obs(k,np.eye(128)[2:4]);chart.admit(q,0,p,pins,phys,x,expected_root=chart.root)
        arc=Archive(m,owner,encoder);ids={}
        for k in keys[3:5]:
            p,pins=qualified(m,k);records=[]
            for sign in (-1,1):
                raw=np.zeros((2,128),'<f4');raw[0,0]=1+sign*.25;raw[1,0]=.5
                gated=np.zeros((2,256),'<f4');gated[0]=raw[0]@W;meta=dict(owner=owner,encoder=encoder,source=k[5],pins=pins,sign=sign,cue='q',gains=[.2,.35])
                records.append((meta,raw,gated,np.array([1,0],dtype='u1'),'actual-fixture'))
            ids[k]=arc.admit(k,0,p,pins,records,expected_root=arc.root)
        g=BatchGateway(arc,arc.issue(),chart,chart.compile(expected_root=chart.root),early,W)
        a=g.prepare([(keys[3],*ids[keys[3]],0)],2e-6);b=g.prepare([(keys[4],*ids[keys[4]],0)],0.)
        x,y,z=g.read_many((a,b,a));np.testing.assert_allclose(x.values,g.read(a).values,atol=2e-6,rtol=0.);np.testing.assert_array_equal(y.values,g.read(b).values);self.assertIs(x,z);self.assertFalse(x.new_fact_authority)
        with self.assertRaises(ValueError):g.read_many((a,Ticket(b.root,b.inner),b))
        w.body.revoke(w.receipts[keys[3][5]][0]);m=m.refresh();arc.refresh(m);chart.refresh(m)
        with self.assertRaises(ValueError):g.read_many((a,b))
