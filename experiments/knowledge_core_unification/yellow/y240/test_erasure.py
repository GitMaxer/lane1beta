import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.erasure import restore
from experiments.knowledge_core_unification.hkb.superposition import values
from ..y225.walsh import layout_arrays,gram
from ..y238.affine import AffinePlan
from .erasure_update import erased_rows,recover

class ErasureTests(unittest.TestCase):
    def test_exact_row_downdate_and_all_modes(self):
        w=world(11213,48);rng=np.random.default_rng(11213)
        for width in (256,512):
            for mode in ('redundant','balanced','dense'):
                m=AffineMemory.acquire(w.body,('sense',),width=width,mode=mode)
                for block in m.blocks[:2]:
                    p=AffinePlan.compile(m,block);s,idx,off=layout_arrays(block,m.seed);A=np.column_stack([slot.columns(width,m.seed) for slot in block.slots]);G=gram(s,idx,off)
                    for free in (0,width//8,width//4,3*width//8,width//2):
                        E=rng.choice(width,free,replace=False);v=block.vector.copy();v[E]=np.nan;live=~np.isnan(v)
                        Z=erased_rows(s,idx,off,E).astype(np.int32);np.testing.assert_allclose(Z/np.sqrt(width),A[E],atol=1e-14)
                        np.testing.assert_allclose(G-Z.T@Z/width,A[live].T@A[live],atol=1e-13)
                        base=restore(block.slots,m.seed,v);candidate=recover(m,block,p,v)
                        self.assertEqual(base is None,candidate.rows is None);self.assertFalse(candidate.execution_permitted)
                        if base is not None:
                            for k,f in base.items():np.testing.assert_allclose(values(f),values(candidate.rows[k]),atol=1e-9)
    def test_stale_and_live_corruption(self):
        w=world(11239,12);m=AffineMemory.acquire(w.body,('sense',),mode='balanced');b=m.blocks[0];p=AffinePlan.compile(m,b)
        v=b.vector.copy();v[0]+=100.;r=recover(m,b,p,v);self.assertIsNone(r.rows)
        w.body.revoke(w.receipts['held-0'][0]);self.assertEqual(recover(m,b,p,b.vector.copy()).method,'stale_or_interference')

if __name__=='__main__':unittest.main()
