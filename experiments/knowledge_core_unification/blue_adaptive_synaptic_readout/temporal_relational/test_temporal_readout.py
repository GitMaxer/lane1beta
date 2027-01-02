import unittest
import numpy as np
from temporal_readout import Tape,encode,reverse_half,project_ca3,unit_work,METHODS,MomentStream,stream_moment,batch_moment_reference

class TestReadout(unittest.TestCase):
    def tape(self):
        x=np.random.default_rng(42).normal(size=(8,2,64));r=np.tile(np.arange(2),(8,1));return Tape(x,r,tuple(range(10,18)),.7)
    def test_exact_width_and_finite(self):
        for m in METHODS:
            y=encode(self.tape(),m);self.assertEqual(y.shape,(64,));self.assertTrue(np.isfinite(y).all())
    def test_sum_kernel_equivalence(self):
        t=self.tape();np.testing.assert_allclose(encode(t,'sum_raw'),encode(t,'sum_kernel'),rtol=0,atol=1e-15)
    def test_sum_order_blind(self):
        t=self.tape();rev=reverse_half(t)
        for m in ('sum_unit','sum_raw','sum_kernel'):np.testing.assert_allclose(encode(t,m),encode(rev,m),atol=1e-15,rtol=0)
        for m in ('bin4','moment4','directed_local'):self.assertGreater(np.linalg.norm(encode(t,m)-encode(rev,m)),1e-3)
    def test_amplitude_homogeneous(self):
        t=self.tape();s=Tape(t.x*.5,t.role,t.ticks,t.ca3)
        for m in METHODS:
            if m!='sum_unit':np.testing.assert_allclose(encode(s,m),.5*encode(t,m),rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(encode(s,'sum_unit'),encode(t,'sum_unit'),rtol=1e-13,atol=1e-13)
    def test_immutable_tape(self):
        t=self.tape()
        with self.assertRaises(ValueError):t.x.flags.writeable=True
        with self.assertRaises(ValueError):t.role.flags.writeable=True
    def test_reject_invalid_tape(self):
        t=self.tape()
        for kwargs in ({'ticks':(1,2,3,4,5,6,7,9)},{'ca3':np.inf},{'role':np.full((8,2),8)},{'x':np.full((8,2,64),np.nan)}):
            args=dict(x=t.x,role=t.role,ticks=t.ticks,ca3=t.ca3);args.update(kwargs)
            with self.assertRaises(ValueError):Tape(**args)
    def test_source_absent_context_neutral(self):
        t=self.tape();r=np.full((8,2),-1);a=Tape(t.x,r,t.ticks,None);b=Tape(t.x,r,t.ticks,1.)
        np.testing.assert_array_equal(encode(a,'role_context'),encode(b,'role_context'))
    def test_ca3_actual_vector_only(self):
        v=np.arange(64,dtype=float)
        self.assertAlmostEqual(project_ca3(v,v),1.);self.assertAlmostEqual(project_ca3(-v,v),-1.)
        for x in ('sha256',np.zeros(64),np.ones(63)):
            with self.assertRaises(ValueError):project_ca3(x,v)
    def test_matched_kernel_budgets(self):
        base=unit_work(8,2,'sum_kernel')
        for m in ('bin4','moment4','role_context','role_shuffle','random4'):self.assertEqual(base,unit_work(8,2,m))
        self.assertEqual(unit_work(8,2,'directed_local'),unit_work(8,2,'static_local'))
    def test_stream_batch_parity(self):
        for seed in range(8):
            t=self.tape();out,storage=stream_moment(t,seed)
            np.testing.assert_array_equal(out,batch_moment_reference(t,seed))
            np.testing.assert_allclose(out,encode(t,'moment4',seed),rtol=0,atol=2e-15)
            self.assertEqual(storage['window_accumulator_bytes'],512)
            self.assertEqual(storage['batch_tape_bytes'],8192)
    def test_stream_fail_closed(self):
        s=MomentStream(2,2,10)
        with self.assertRaises(ValueError):s.add(12,np.ones((2,64)))
        s.add(11,np.ones((2,64)))
        with self.assertRaises(ValueError):s.finish()
        with self.assertRaises(ValueError):s.add(11,np.ones((2,64)))
        s.add(12,np.ones((2,64)));s.finish()
        with self.assertRaises(ValueError):s.finish()
        with self.assertRaises(ValueError):s.add(13,np.ones((2,64)))
if __name__=='__main__':unittest.main()
