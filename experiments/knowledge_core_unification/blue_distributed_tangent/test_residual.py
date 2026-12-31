import unittest
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .manifold import fit,ManifoldMemory
from .manifold_world import calibration
from .residual_world import held
from .orthogonal import OrthoMemory
from .content import search
from .test_content import cue,compare

class ResidualTests(unittest.TestCase):
    def test_lossless_sparse_residual_and_dense_fallback(self):
        for seed in (10061,10067):
            chart=fit(calibration(seed),HOME,"sense")
            for noise in (1,2,3):
                b,s,q=held(seed,32,noise)
                r=ManifoldMemory.acquire(b,("sense",),(chart,),residual_limit=2)
                plain=ManifoldMemory.acquire(b,("sense",),(chart,))
                old=OrthoMemory.acquire(b,("sense",))
                ks=tuple(address(Query.parse(x)) for x in q.values())
                out=r.read_batch(ks);ref=old.read_batch(ks)
                for k in ks:np.testing.assert_allclose(values(out[k][1]),values(ref[k][1]),atol=1e-10)
                self.assertEqual(plain.allocation()["compressed"],0)
                if noise<=2:self.assertEqual(r.allocation()["residual_slots"],32)
                if noise==3:self.assertLess(r.allocation()["residual_slots"],32)
    def test_direct_search_with_residuals(self):
        c=fit(calibration(10061),HOME,"sense");b,s,_=held(10061,64,2)
        m=ManifoldMemory.acquire(b,("sense",),(c,),residual_limit=2)
        for who in ("held-0","held-31","held-63"):
            q=cue(s[who]);args=(m,HOME,"sense","agent","patient",q)
            compare(search(*args,prune=False,reference=True),search(*args,prune=False))
if __name__=="__main__":unittest.main()
