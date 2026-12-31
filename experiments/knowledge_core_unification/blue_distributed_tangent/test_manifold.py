import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .manifold import fit,ManifoldMemory,Page
from .manifold_world import calibration,held,write,draw
from .orthogonal import OrthoMemory

class ManifoldTests(unittest.TestCase):
    def test_independent_calibration_and_negative_controls(self):
        for seed in (9801,9803):
            c=fit(calibration(seed),HOME,"sense")
            self.assertTrue(c.accepted);self.assertEqual(c.rank,8);self.assertLess(c.cal_error,1e-10)
            random=fit(calibration(seed,"independent"),HOME,"sense")
            self.assertFalse(random.accepted);self.assertEqual(random.rank,24)
            transient=fit(calibration(seed,"spurious"),HOME,"sense")
            self.assertEqual(transient.rank,8);self.assertFalse(transient.accepted);self.assertGreater(transient.cal_error,.01)
    def test_exact_fallback_and_storage(self):
        c=fit(calibration(9801),HOME,"sense")
        b,states,q=held(9801,128,.25)
        for width in (256,512):
            m=ManifoldMemory.acquire(b,("sense",),(c,),width=width)
            old=OrthoMemory.acquire(b,("sense",),width=width)
            self.assertEqual(m.allocation()["compressed"],96)
            self.assertLess(m.allocation()["payload"],old.allocation()["payload"])
            ks=tuple(address(Query.parse(x)) for x in q.values())
            a=m.read_batch(ks);r=old.read_batch(ks)
            for k in ks:np.testing.assert_allclose(values(a[k][1]),values(r[k][1]),atol=1e-10,rtol=0)
    def test_frozen_theta_local_update_and_ood_admission(self):
        c=fit(calibration(9801),HOME,"sense");b,states,q=held(9801,32)
        m=ManifoldMemory.acquire(b,("sense",),(c,))
        keys=tuple(address(Query.parse(x)) for x in q.values());k=address(Query.parse(q["held-0"]))
        pre=m.read_batch(keys);theta=c.digest
        write(b,"held-0",draw(np.random.default_rng(42)),1)
        self.assertEqual(m.recover(k)[0],"stale")
        n=m.refresh();self.assertEqual(n.allocation()["compressed"],32)
        self.assertIn("local_delta",n.updates);self.assertEqual(c.digest,theta)
        write(b,"held-0",draw(np.random.default_rng(43),False),2)
        n=n.refresh();self.assertEqual(n.allocation()["compressed"],31)
        self.assertEqual(c.digest,theta);after=n.read_batch(keys)
        for other in keys:
            if other!=k:np.testing.assert_allclose(values(pre[other][1]),values(after[other][1]),atol=1e-10)
        write(b,"held-0",states["held-0"],3)
        n=n.refresh();self.assertEqual(n.allocation()["compressed"],32)
        np.testing.assert_allclose(values(n.recover(k)[1]),values(pre[k][1]),atol=1e-10)
    def test_group_overlap_and_mask_change_no_imputation(self):
        c=fit(calibration(9801),HOME,"sense");b,states,q=held(9801,4)
        # Another owner reporting a calibration group is not independent
        # according to the declared provenance. Use full observed coordinates.
        from ..hkb.body import KnowledgeBody
        from ..hkb.bound_world import ROLES
        b=KnowledgeBody("overlap-test",[*states,"sensor"],{"sense":ROLES})
        for who,state in states.items():write(b,who,state,groups=c.groups[:2] if who=="held-0" else None)
        m=ManifoldMemory.acquire(b,("sense",),(c,))
        self.assertEqual(m.allocation()["compressed"],3)
        k=address(Query.parse(q["held-1"]));reduced=dict(states["held-1"]);reduced.pop(next(iter(reduced)))
        write(b,"held-1",reduced,1);m=m.refresh()
        self.assertEqual(m.allocation()["compressed"],2)
        f=m.recover(k)[1]
        self.assertEqual(f.mask.bit_count(),7)
        self.assertEqual({i for i,_,_ in f.rows},set(reduced))
    def test_bad_signal_and_stale_chart(self):
        cal=calibration(9801);c=fit(cal,HOME,"sense");b,s,q=held(9801,8)
        m=ManifoldMemory.acquire(b,("sense",),(c,));k=address(Query.parse(q["held-0"]))
        p=m.pages[0];bad=replace(m,pages=(Page(p.slots,bytes(len(p.signal))),)+m.pages[1:])
        self.assertEqual(bad.recover(k)[0],"interference")
        # Independent calibration mutation rejects old chart and every derived read.
        from ..hkb.body import _receipt
        receipt=_receipt(next(iter(cal._active.values()))[0])
        cal.revoke(receipt)
        self.assertFalse(c.current());self.assertEqual(m.recover(k)[0],"stale")
        with self.assertRaises(ValueError):m.refresh()
if __name__=="__main__":unittest.main()
