import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory
from experiments.knowledge_core_unification.hkb.bound_world import world,record
from experiments.knowledge_core_unification.hkb.superposition import values
from ..y238.affine import AffinePlan
from ..y242.interleave import Interleaver
from .verified import verify

class VerifiedTests(unittest.TestCase):
    def test_in_span_forgery_and_unaffected_witness(self):
        w=world(11411,12);m=AffineMemory.acquire(w.body,('sense',),mode='redundant');b=m.blocks[0];p=AffinePlan.compile(m,b);keys=tuple(s.key for s in b.slots);slot=b.slots[0];f=m.recover(slot.key)[1];_,l,_=f.rows[0]
        d=np.zeros(4*slot.mask.bit_count());d[3]=(1 if l<63 else -1)/63
        wrong=b.vector+slot.columns(m.width,m.seed)@d
        r=verify(m,b,p,wrong,keys);self.assertEqual(r.rows[0][0],'interference');self.assertTrue(all(s=='witness_verified' for s,_ in r.rows[1:]));self.assertFalse(r.execution_permitted)
        for k,(_,got) in zip(keys[1:],r.rows[1:],strict=True):np.testing.assert_allclose(values(got),values(m.recover(k)[1]),atol=1e-10)
    def test_interleaved_known_erasures_and_revocation(self):
        w=world(11417,12);m=AffineMemory.acquire(w.body,('sense',),mode='redundant');b=m.blocks[0];p=AffinePlan.compile(m,b);i=Interleaver.compile(m.owner._owner.namespace,m.seed,b);k=b.slots[0].key;v=i.encode(b.vector);v[::4]=np.nan
        r=verify(m,b,p,v,(k,k),interleaver=i);self.assertEqual(r.rows[0][0],'witness_verified');self.assertEqual(r.rows[0],r.rows[1]);np.testing.assert_allclose(values(r.rows[0][1]),values(m.recover(k)[1]),atol=1e-10)
        self.assertEqual(verify(m,b,p,v,(k,),interleaver=Interleaver.compile('other',m.seed,b)).rows[0][0],'transport_layout')
        w.body.revoke(w.receipts[k[5]][0]);self.assertEqual(verify(m,b,p,v,(k,),interleaver=i).rows[0][0],'stale')
    def test_no_factual_substitution_when_geometry_fails(self):
        w=world(11419,12);m=AffineMemory.acquire(w.body,('sense',),mode='dense');b=m.blocks[0];p=AffinePlan.compile(m,b);k=b.slots[0].key;v=b.vector.copy();v[:]=np.nan
        self.assertEqual(m.recover(k)[0],'recovered');r=verify(m,b,p,v,(k,));self.assertEqual(r.rows,(('interference',None),))

if __name__=='__main__':unittest.main()
