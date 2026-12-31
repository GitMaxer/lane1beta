import unittest,numpy as np
from .protected_effect_growth import observe,ProtectedEffectGrowth
class GrowthTests(unittest.TestCase):
    def test_append_retire_replay_and_prior_span(self):
        rng=np.random.default_rng(42);width=64;ep='a'*64
        o=[observe(str(i),f'{i:064x}',[rng.normal(size=width)],rng.normal(size=3),max_width=width) for i in range(20)]
        m=ProtectedEffectGrowth(o[:8],ep,initial_width=8,max_width=width,extensions=(8,16,32),conflict_tolerance=(2.,2.,2.))
        def infer(m,o):return m.infer(o.raw_keys[0],expected=m.pin(),expected_encoder=ep).vector
        before=[infer(m,v) for v in o[:8]];p=m.pin();p=m.append(o[8:12],expected=p)
        self.assertTrue(np.allclose(before,[infer(m,v) for v in o[:8]],atol=1e-10,rtol=0))
        mid=[infer(m,v) for v in o[:12]];p=m.append(o[12:16],expected=p)
        self.assertTrue(np.allclose(mid,[infer(m,v) for v in o[:12]],atol=1e-10,rtol=0))
        with self.assertRaises(ValueError):m.append(o[8:9],expected=p)
        self.assertEqual(p,m.pin())
        p=m.retire(o[8].source,o[8].source_pin,expected=p)
        ref=ProtectedEffectGrowth(o[:8],ep,initial_width=8,max_width=width,extensions=(8,16,32),conflict_tolerance=(2.,2.,2.))
        ref.append(o[9:12],expected=ref.pin());ref.append(o[12:16],expected=ref.pin())
        self.assertEqual(m.diagnostics()['widths'],ref.diagnostics()['widths'])
        self.assertTrue(np.array_equal(m.diagnostics()['weight'],ref.diagnostics()['weight']))
    def test_conflicting_equal_cue_refused(self):
        rng=np.random.default_rng(1);x=rng.normal(size=32)
        a=observe('a','1'*64,[x],[1.,0.,0.],max_width=32);b=observe('b','2'*64,[x],[-1.,0.,0.],max_width=32)
        m=ProtectedEffectGrowth((a,), 'a'*64,initial_width=8,max_width=32,extensions=(8,16),conflict_tolerance=(.5,.5,.5))
        r=m.query(x,expected=m.pin(),expected_encoder='a'*64);self.assertIsNotNone(r)
        p=m.append((b,),expected=m.pin())
        self.assertIsNone(m.query(x,expected=p,expected_encoder='a'*64))
        self.assertIsNone(m.resolve(r,x,expected=p,expected_encoder='a'*64,expected_receipt=r.digest()))
