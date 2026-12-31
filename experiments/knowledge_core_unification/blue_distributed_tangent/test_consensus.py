import unittest
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .robust_world import calibration
from .consensus_geometry import fit_consensus
from .residual_world import held
from .manifold import ManifoldMemory
from .orthogonal import OrthoMemory

class ConsensusTests(unittest.TestCase):
    def test_noisy_independent_groups_and_rank_recovery(self):
        for seed in (10217,10223):
            b=calibration(seed);r=fit_consensus(b,HOME,"sense")
            self.assertIsNotNone(r.chart);self.assertEqual(r.rank,8)
            self.assertEqual((r.fit_exact,r.cal_exact),(128,64))
            n=fit_consensus(calibration(seed,structured=False),HOME,"sense")
            self.assertIsNone(n.chart)
    def test_fresh_noisy_fields_preserved_not_denoised(self):
        r=fit_consensus(calibration(10217),HOME,"sense")
        b,_,q=held(10217,32,2)
        m=ManifoldMemory.acquire(b,("sense",),(r.chart,),residual_limit=2)
        o=OrthoMemory.acquire(b,("sense",));ks=tuple(address(Query.parse(x)) for x in q.values())
        self.assertEqual(m.allocation()["residual_slots"],32)
        a=m.read_batch(ks);z=o.read_batch(ks)
        for k in ks:np.testing.assert_allclose(values(a[k][1]),values(z[k][1]),atol=1e-10)
if __name__=="__main__":unittest.main()
