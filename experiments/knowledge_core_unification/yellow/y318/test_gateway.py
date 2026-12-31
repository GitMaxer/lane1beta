import unittest,base64
import numpy as np
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y276.bank import digest
from ..y292.envelope import replay
from .gateway import PhysicalArchive
class Tests(unittest.TestCase):
    def test_exact_lifecycle(self):
        def enc(a):
            b=a.tobytes();return dict(shape=list(a.shape),sha256=sha256(b).hexdigest(),base64=base64.b64encode(b).decode())
        w=world(94441,8);m=Memory.acquire(w.body,('sense',),width=256,seed=10)
        t=np.arange(128).reshape(-1,1);u=np.full((128,1),.2,dtype='<f4');initial=np.zeros(128,dtype='<f4');rec=dict(targets=t.tolist(),weights=enc(u),initial=enc(initial),base_retention=.7)
        arc=PhysicalArchive(m,'o','e',rec);keys=[(*HOME,'sense','agent',s,'patient') for s in list(w.states)[:2]];rq=[]
        h=np.full(7,.5);env=np.zeros((7,128),dtype='<f4');env[1,0]=1;a=replay(initial,env,t,u,.7,h);src=np.where(a==0,-1,np.where(env>0,0,-2)).astype('i1')
        for k in keys:
            p,pins=qualified(m,k);meta=dict(owner='o',encoder='e',source=k[5],pins=pins,graph=arc._graph_pin,raw=digest(a.tobytes()))
            rid,=arc.admit(k,0,p,pins,[(meta,a,src,h,'physical-receipt')],expected_root=arc.root);rq.extend((k,rid,j) for j in range(len(h)))
        plan=arc.issue();out=arc.read(rq,plan);self.assertEqual([x.kind for x in out[:3]],['raw_silence','zonal_observation','recurrent_only'])
        np.testing.assert_array_equal(np.stack([v.raw for v in out[:7]]),a)
        self.assertTrue(all(not v.new_fact_authority and not v.raw.flags.writeable for v in out))
        with self.assertRaises(ValueError):arc.read([*rq,(keys[0],rq[0][1],99)],plan)
        w.body.revoke(w.receipts[keys[0][5]][0]);m=m.refresh();self.assertEqual(arc.refresh(m)['revoked'],1)
        with self.assertRaises(ValueError):arc.read(rq,plan)
        p2=arc.issue()
        with self.assertRaises(ValueError):arc.read(rq,p2)
        np.testing.assert_array_equal(np.stack([v.raw for v in arc.read(rq[7:],p2)]),a)
if __name__=='__main__':unittest.main()
