import unittest
import numpy as np
from causal_mixer import ClockScope,CausalMixer,encode,reference_batch,walsh,block_walsh4,work,METHODS

class Test(unittest.TestCase):
    def tape(self,T=8):
        rng=np.random.default_rng(42+T);return rng.normal(size=(T,2,64)),rng.integers(-1,6,size=(T,2))
    def test_walsh_full_support_and_norm(self):
        eye=walsh(np.eye(64));self.assertTrue(np.all(eye!=0));np.testing.assert_allclose(eye@eye.T,np.eye(64),atol=0,rtol=0)
        np.testing.assert_array_equal(walsh(walsh(np.eye(64))),np.eye(64))
    def test_h4_group_full_support_and_cost(self):
        x=block_walsh4(np.eye(64));np.testing.assert_array_equal(x@x.T,np.eye(64));self.assertTrue(np.all(np.count_nonzero(x.reshape(64,4,16),axis=2)==1))
        a=work(16,2,'cycle_skew');b=work(16,2,'cycle_skew_h4');self.assertEqual(a['addsub']-b['addsub'],256*16*2)
        self.assertEqual(b['products'],work(16,2,'cycle_abs_h4')['products'])
    def test_exact_width_and_batch_parity(self):
        for T in (1,8,16,32):
            x,r=self.tape(T)
            for m in METHODS:
                a=encode(x,r,m);self.assertEqual(a.shape,(64,));self.assertTrue(np.isfinite(a).all());np.testing.assert_array_equal(a,reference_batch(x,r,m))
    def test_amplitude_homogeneity(self):
        x,r=self.tape()
        for m in METHODS:np.testing.assert_allclose(encode(x*.5,r,m),encode(x,r,m)*.5,rtol=0,atol=1e-15)
    def test_scope_and_clock(self):
        s=ClockScope('owner','source',3,20,2,2);a=CausalMixer(s);x,r=self.tape(2)
        def add(t=21,o='owner',src='source',rev=3,i=0):a.add(owner=o,input_source=src,revision=rev,tick=t,frame=x[i],roles=r[i])
        for kw in ({'o':'foreign'},{'src':'mixed'},{'rev':4},{'t':22}):
            with self.assertRaises(ValueError):add(**kw)
        add();
        with self.assertRaises(ValueError):add()
        with self.assertRaises(ValueError):a.finish()
        add(t=22,i=1);self.assertEqual(a.finish().shape,(64,))
        with self.assertRaises(ValueError):a.finish()
        with self.assertRaises(ValueError):add(t=23)
    def test_serialization_no_causal_order_within_tick(self):
        x,r=self.tape()
        for m in METHODS:np.testing.assert_array_equal(encode(x,r,m),encode(x[:,::-1],r[:,::-1],m))
    def test_role_null_invariance_and_role_binding(self):
        x,r=self.tape();r=np.tile([0,1],(8,1));sl=r[:,::-1].copy()
        self.assertGreater(np.linalg.norm(encode(x,r,'gated_state')-encode(x,sl,'gated_state')),1e-4)
        np.testing.assert_array_equal(encode(x,r,'gated_role_null'),encode(x,sl,'gated_role_null'))
    def test_missing_role_does_not_invent_provenance(self):
        x,r=self.tape();r[:]=-1
        for m in ('gated_state','gated_input','innovation_gated','innovation_input','directed_lag','directed_static'):
            np.testing.assert_array_equal(encode(x,r,m)[48:],np.zeros(16))
    def test_matched_family_work(self):
        g=work(8,2,'gated_state')
        for m in ('gated_input','gated_role_null','gated_role_shuffle'):self.assertEqual(g,work(8,2,m))
        self.assertEqual(work(16,2,'innovation_gated'),work(16,2,'innovation_input'))
        self.assertEqual(work(16,2,'directed_lag'),work(16,2,'directed_static'))
    def test_adversarial_moments_nonzero_gated(self):
        p=np.random.default_rng(719).permutation(64);i=p[16]
        for T,g in ((8,np.array([1,-3,3,-1])),(16,np.array([0,0,-1,5,-10,10,-5,1]))):
            h=T//2;a=np.zeros((T,2,64));b=a.copy();a[:h,0,i]=.25;b[:h,0,i]=.25;a[h:,0,i]=g*.125;b[h:,0,i]=g[::-1]*.125;r=np.zeros((T,2),dtype=int)
            for m in ('gated_state','innovation_gated','gated_input','innovation_input'):
                self.assertGreater(np.linalg.norm(encode(a,r,m)-encode(b,r,m)),1e-8)
            if T==16:np.testing.assert_allclose(encode(a,r,'mixed_moment'),encode(b,r,'mixed_moment'),rtol=0,atol=1e-15)
    def test_closed_skew_shift_translation_reversal(self):
        x=np.zeros((16,2,64));x[:8,0,9]=.1;g=np.array([0,0,-1,5,-10,10,-5,1.]);x[8:,0,9]=g;r=np.zeros((16,2),dtype=int)
        z=encode(x,r,'cycle_skew')[32:48]
        self.assertGreater(np.linalg.norm(z),1e-4)
        for shift in range(8):
            y=x.copy();y[8:]=np.roll(y[8:],shift,axis=0);y[8:]+=.37
            np.testing.assert_allclose(encode(y,r,'cycle_skew')[32:48],z,rtol=0,atol=5e-15)
        y=x.copy();y[8:]=y[8:][::-1]
        np.testing.assert_allclose(encode(y,r,'cycle_skew')[32:48],-z,rtol=0,atol=5e-15)
        np.testing.assert_allclose(encode(y,r,'cycle_abs')[32:48],encode(x,r,'cycle_abs')[32:48],rtol=0,atol=5e-15)
    def test_closed_skew_not_injective(self):
        x=np.zeros((8,2,64));x[4:,0,0]=[1,2,1,2];r=np.zeros((8,2),dtype=int);y=x.copy();y[4:]=y[4:][::-1]
        # Cyclic order has deliberately discarded absolute phase/origin.
        np.testing.assert_allclose(encode(x,r,'cycle_skew')[32:48],encode(y,r,'cycle_skew')[32:48],rtol=0,atol=1e-15)
        # Separate recency channel may still retain that axis.
        self.assertGreater(np.linalg.norm(encode(x,r,'cycle_skew')-encode(y,r,'cycle_skew')),1e-6)
if __name__=='__main__':unittest.main()
