import unittest,numpy as np
from .protected_effect_growth import observe,ProtectedEffectGrowth
from .prepared_protected_effect_growth import PreparedProtectedEffectGrowth
class PreparedGrowthTests(unittest.TestCase):
    def test_exact_packed_equivalence_and_stale(self):
        rng=np.random.default_rng(42);width=64;ep='a'*64
        o=[observe(str(i),f'{i:064x}',[rng.normal(size=width)],rng.normal(size=3),max_width=width) for i in range(20)]
        kw=dict(initial_width=8,max_width=width,extensions=(8,16,32),conflict_tolerance=(3.,3.,3.))
        a=ProtectedEffectGrowth(o[:8],ep,**kw);b=PreparedProtectedEffectGrowth(o[:8],ep,**kw)
        self.assertEqual(a.pin(),b.pin())
        for w in (o[8:12],o[12:16]):
            pa=a.append(w,expected=a.pin());pb=b.append(w,expected=b.pin());self.assertEqual(pa,pb)
            for x in o[:16]:
                self.assertEqual(a.infer(x.raw_keys[0],expected=pa,expected_encoder=ep),b.infer(x.raw_keys[0],expected=pb,expected_encoder=ep))
        ra=a.query(o[8].raw_keys[0],expected=a.pin(),expected_encoder=ep)
        if ra is not None:self.assertIsNotNone(b.resolve(ra,o[8].raw_keys[0],expected=b.pin(),expected_encoder=ep,expected_receipt=ra.digest()))
        p=a.retire(o[8].source,o[8].source_pin,expected=a.pin());q=b.retire(o[8].source,o[8].source_pin,expected=b.pin());self.assertEqual(p,q)
        self.assertTrue(np.array_equal(a.diagnostics()['weight'],b.diagnostics()['weight']))
