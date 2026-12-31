import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.erasure import restore
from .interleave import Interleaver

class InterleaveTests(unittest.TestCase):
    def test_exact_roundtrip_and_erasure_layout(self):
        w=world(11339,12);m=AffineMemory.acquire(w.body,('sense',),mode='redundant');b=m.blocks[0];p=Interleaver.compile(m.owner._owner.namespace,m.seed,b)
        self.assertEqual(p,Interleaver.compile(m.owner._owner.namespace,m.seed,b));self.assertEqual(len(set(p.permutation)),m.width)
        physical=p.encode(b.vector);self.assertEqual(physical.nbytes,b.vector.nbytes);self.assertEqual(p.decode(physical).tobytes(),b.vector.tobytes())
        v=physical.copy();v[:64]=np.nan;logical=p.decode(v);self.assertEqual(np.isnan(logical).sum(),64)
        self.assertEqual(p.recover(m.owner._owner.namespace,m.seed,b,v),restore(b.slots,m.seed,logical))
        self.assertIsNone(p.recover('wrong-owner',m.seed,b,v))

if __name__=='__main__':unittest.main()
