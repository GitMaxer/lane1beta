"""Regression: an unrelated Atlas revision cannot re-certify a corrupted M page."""
from dataclasses import replace
import unittest
import numpy as np

from ..hkb.bound_world import world, report, calibration, HOME, PATHS, target
from ..hkb.contract import LABELS, Query
from ..hkb.lattice import Field
from ..hkb.superposition import Memory, Page, values
from ..hkb.trajectory import freeze, travel


class RefreshIntegrity(unittest.TestCase):
    def test_coherent_corruption_not_rehashed_on_unrelated_epoch(self):
        for seed in (9689,9697,9701):
            for width,n in ((256,24),(512,48)):
                w=world(seed,n)
                m=Memory.acquire(w.body,("sense",),width=width,seed=seed)
                self.assertGreaterEqual(len(m.pages),2)
                page=m.pages[0]
                slot=page.slots[0]
                who=slot.key[-2]
                original=page.unbind(m.seed)[slot.key]
                new=Field(tuple((i,level,tuple(np.roll(p,1))) for i,level,p in original.rows))
                fake=Page(page.slots,(page.vector+slot.columns(width,seed)@(
                    values(new)-values(original))).astype("<f8").tobytes())
                tampered=replace(m,pages=(fake,*m.pages[1:]))
                self.assertFalse(tampered.content_current())
                self.assertEqual(tampered.recover(slot.key)[0],"interference")
                self.assertGreater(float(np.max(np.abs(values(new)-values(original)))),.01)
                with self.assertRaisesRegex(ValueError,"corrupt prior memory generation"):
                    tampered.refresh()
                other=m.pages[-1].slots[-1].key[-2]
                self.assertNotEqual(who,other)
                # Same actual evidence value, new source revision in another page.
                w.body.write(report("obs-"+other,"red",other,w.states[other],1),expected_prior=0)
                self.assertFalse(m.current())
                with self.assertRaisesRegex(ValueError,"corrupt prior memory generation"):
                    tampered.refresh()
                # Normal refresh reuses an intact page; clean rebuild agrees.
                fresh=m.refresh()
                self.assertTrue(fresh.content_current())
                self.assertTrue(any(p is page for p in fresh.pages))
                clean=Memory.acquire(w.body,("sense",),width=width,seed=seed)
                self.assertEqual(fresh.generation,clean.generation)
                np.testing.assert_allclose(values(fresh.recover(slot.key)[1]),values(original),atol=1e-10,rtol=0.)
                # Frozen program's actual trajectory still reflects witnessed content.
                cal,maps,_=calibration(seed)
                program=freeze(cal,HOME,("a","b"))
                out=travel(fresh,program,w.queries[who],PATHS[0])
                self.assertEqual(out.status,"inferred")
                expected=target(w.states[who],PATHS[0],maps)
                for k,v in out.inferred:
                    np.testing.assert_allclose(v,expected[LABELS.index(k)],atol=1e-10,rtol=0.)


if __name__=="__main__":
    unittest.main()
