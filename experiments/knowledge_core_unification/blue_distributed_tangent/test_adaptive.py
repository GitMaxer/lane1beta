import unittest
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .manifold import fit
from .manifold_world import calibration,held,write,draw
from .adaptive import AdaptiveMemory

class AdaptiveTests(unittest.TestCase):
    def test_exact_cost_and_conservative_fallback(self):
        c=fit(calibration(10031),HOME,"sense")
        for width in (256,512):
            for n,tail,qualified in ((32,0.,False),(128,0.,True),(128,1.,False)):
                b,s,q=held(10031,n,tail);m=AdaptiveMemory.acquire(b,("sense",),(c,),width=width)
                self.assertEqual(bool(m.decision.selected),qualified)
                self.assertLessEqual(m.decision.selected_bytes,m.decision.full_bytes)
                self.assertEqual(m.allocation()["with_catalog_bytes"],m.decision.selected_bytes+m.decision.inactive_catalog_bytes)
    def test_dynamic_selection_changes_without_retraining(self):
        c=fit(calibration(10031),HOME,"sense");b,states,q=held(10031,128,1.)
        m=AdaptiveMemory.acquire(b,("sense",),(c,));self.assertFalse(m.decision.selected)
        keys={who:address(Query.parse(packet)) for who,packet in q.items()}
        prior={who:m.backend.recover(k)[1] for who,k in keys.items() if int(who.split("-")[1])>=96}
        rng=np.random.default_rng(42);pin=c.digest
        for i in range(96):write(b,f"held-{i}",draw(rng,True),1)
        n=m.refresh();self.assertTrue(n.decision.selected);self.assertEqual(c.digest,pin)
        self.assertNotEqual(n.backend.generation,m.backend.generation)
        self.assertEqual(n.backend.allocation()["compressed"],96)
        for who,f in prior.items():np.testing.assert_allclose(values(n.backend.recover(keys[who])[1]),values(f),atol=1e-10)
        for i in range(96):write(b,f"held-{i}",states[f"held-{i}"],2)
        r=n.refresh();self.assertFalse(r.decision.selected);self.assertEqual(c.digest,pin)
        for who,f in prior.items():np.testing.assert_allclose(values(r.backend.recover(keys[who])[1]),values(f),atol=1e-10)
if __name__=="__main__":unittest.main()
