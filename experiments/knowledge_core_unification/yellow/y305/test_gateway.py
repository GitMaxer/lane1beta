import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y276.bank import digest
from ..y291.qualified_archive import Archive
from ..y297.chart import Chart
from .gateway import Gateway
class Tests(unittest.TestCase):
    def test_scoped_pair_projection(self):
        w=world(91003,8);m=Memory.acquire(w.body,('sense',),width=256,seed=1);keys=[(*HOME,'sense','agent',s,'patient') for s in w.states]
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
        ap=arc.issue();cp=chart.compile(expected_root=chart.root);g=Gateway(arc,ap,chart,cp,early,W)
        t=g.prepare([(k,*ids[k],0) for k in keys[3:5]],2e-6);r=g.read(t);np.testing.assert_allclose(r.values,np.broadcast_to(W[0].astype(float)*.25,(2,256)),rtol=0.,atol=2e-6);self.assertFalse(r.new_fact_authority)
        with self.assertRaises(ValueError):g.prepare([(keys[3],*ids[keys[3]],1)],2e-6)
        with self.assertRaises(ValueError):g.prepare([(keys[3],ids[keys[3]][1],ids[keys[3]][0],0)],2e-6)
        corrupt=list(early);k,p,pins,phys,x=corrupt[0];corrupt[0]=(k,p,pins,phys,x*2)
        with self.assertRaises(ValueError):Gateway(arc,ap,chart,cp,corrupt,W)
        w.body.revoke(w.receipts[keys[3][5]][0]);m=m.refresh();arc.refresh(m);chart.refresh(m)
        with self.assertRaises(ValueError):g.read(t)
        h=Gateway(arc,arc.issue(),chart,chart.compile(expected_root=chart.root),early,W)
        with self.assertRaises(ValueError):h.prepare([(keys[3],*ids[keys[3]],0)],2e-6)
        np.testing.assert_array_equal(h.read(h.prepare([(keys[4],*ids[keys[4]],0)],2e-6)).values,r.values[1:])
