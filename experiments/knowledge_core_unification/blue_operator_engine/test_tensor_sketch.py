import unittest
import numpy as np
from .tensor_sketch import BlockCircular, TensorSketch, StreamingTensorSketch, TensorProductSketch, CachedPairScatter

class TensorTests(unittest.TestCase):
    def test_exact_parity_unequal_dimensions(self):
        for seed in range(4):
            rng=np.random.default_rng(seed+2000)
            for p,q,m in ((24,24,64),(24,16,32),(13,19,17),(17,5,1),(32,64,127)):
                op=TensorSketch.create(p,q,m,seed)
                for k in (0,1,3,p):
                    a=rng.normal(size=p);b=rng.normal(size=q)
                    a[rng.permutation(p)[min(k,p):]]=0
                    b[rng.permutation(q)[min(k,q):]]=0
                    ref=op.bind(a,b,'outer')
                    for mode in ('event','dense','fft','auto'):
                        np.testing.assert_allclose(op.bind(a,b,mode),ref,atol=2e-12,rtol=1e-12)

    def test_cancelled_collisions_and_cross_role(self):
        op=TensorSketch([0,0],[1,1],[1,-1],[1,1],3)
        r=op.receipt([3,3],[2,4])
        self.assertEqual(r.hash_terms,4)
        self.assertEqual(r.left_sketch_nnz,0)
        self.assertEqual(r.products,0)
        np.testing.assert_array_equal(r.value,np.zeros(3))
        np.testing.assert_array_equal(r.value,op.bind([3,3],[2,4],'outer'))
        op=TensorSketch.create(24,24,64,222)
        a=np.arange(24)+1;b=np.arange(24)[::-1]+.5
        self.assertFalse(np.allclose(op.bind(a,b),op.bind(b,a))) # independent role maps
        # hash sketch itself is many-to-one; explicit witness (p*q > m)
        integer_hashes=(op.left_hash[:,None]+op.right_hash[None,:])%64
        self.assertLess(len(np.unique(integer_hashes)),24*24)

    def test_immutable_and_validation(self):
        op=TensorSketch.create(24,16,32,1)
        with self.assertRaises(ValueError): op.left_hash.setflags(write=True)
        a=np.ones(24);b=np.ones(16)
        with self.assertRaises(ValueError): op.bind(a,b).setflags(write=True)
        with self.assertRaises(ValueError): op.bind(a,b,'invalid')
        with self.assertRaises(ValueError): op.bind(a[:-1],b)
        with self.assertRaises(ValueError): op.bind(a*np.nan,b)
        with self.assertRaises(ValueError): op.bind(a,b,'auto',-2)
        with self.assertRaises(ValueError): TensorSketch([0],[4],[1],[1],4)
        with self.assertRaises(ValueError): TensorSketch([0],[1],[0],[1],4)
        with self.assertRaises(ValueError): TensorSketch.create(1,1,0,1)

    def test_linearity_and_bilinearity(self):
        rng=np.random.default_rng(12033)
        op=TensorSketch.create(24,16,63,321)
        a,b=rng.normal(size=24),rng.normal(size=24)
        c,d=rng.normal(size=16),rng.normal(size=16)
        np.testing.assert_allclose(op.bind(a+b,c+d),
                 op.bind(a,c)+op.bind(a,d)+op.bind(b,c)+op.bind(b,d),atol=1e-12)

    def test_block_locality_and_inverse(self):
        rng=np.random.default_rng(18033)
        sizes=(24,24,16)
        a=rng.normal(size=sum(sizes));b=np.zeros_like(a)
        for off,sz in zip((0,24,48),sizes):
            b[off+rng.integers(sz)]=rng.choice([-1,1])
        result=BlockCircular.bind(a,b,sizes)
        np.testing.assert_array_equal(BlockCircular.unbind_onehot(result,b,sizes),a)
        a2=a.copy();a2[4:11]+=7
        np.testing.assert_array_equal(BlockCircular.bind(a2,b,sizes)[24:],result[24:])
        for mode in ('fft','dense'):
            np.testing.assert_allclose(BlockCircular.bind(a,b,sizes,mode),result,atol=1e-12)
        with self.assertRaises(ValueError): BlockCircular.unbind_onehot(result,np.ones_like(a),sizes)
        with self.assertRaises(ValueError): BlockCircular.bind(a,b,())
        # Exact failure witness: local all-ones filter loses any zero-sum subspace.
        np.testing.assert_array_equal(BlockCircular.bind([1,-1],[1,1],[2]),np.zeros(2))

    def test_streaming_deltas_and_no_rewrites(self):
        rng=np.random.default_rng(141)
        op=TensorSketch.create(24,16,64,121)
        a=rng.normal(size=24);b=rng.normal(size=16)
        state=StreamingTensorSketch(op,a,b)
        a_initial=a.copy()
        for i in range(128):
            da=np.zeros_like(a);db=np.zeros_like(b)
            da[rng.integers(len(a))]=rng.normal()
            db[rng.integers(len(b))]=rng.normal()
            v,n=state.update(da,db)
            a+=da;b+=db
            np.testing.assert_allclose(v,op.bind(a,b,'outer'),atol=2e-12)
            self.assertLessEqual(n,len(a)+len(b)+1)
        restored=state.rebase()
        np.testing.assert_array_equal(restored,op.bind(a,b))
        old=state.value.copy()
        with self.assertRaises(ValueError): state.update(a[:-1],b)
        np.testing.assert_array_equal(state.value,old)
        self.assertEqual(a_initial.shape,(24,))

    def test_multiway_no_rehash_composition(self):
        import itertools
        rng=np.random.default_rng(4137)
        for width in (17,64,127):
            op=TensorProductSketch((24,24,16),width,4137)
            self.assertEqual(op.role_dims,(24,24,16))
            with self.assertRaises((AttributeError,TypeError)): op._width=2
            with self.assertRaises((AttributeError,TypeError)): op._hash=()
            with self.assertRaises(ValueError): op._sign[0].setflags(write=True)
            vs=[rng.normal(size=n) for n in (24,24,16)]
            for a in vs: a[::3]=0
            ref=op.bind(vs,'outer')
            for order in itertools.permutations(range(3)):
                for mode in ('event','dense','fft','auto'):
                    np.testing.assert_allclose(op.bind(vs,mode,order),ref,atol=2e-12,rtol=1e-12)
            np.testing.assert_allclose(op.bind(vs,order='support_cost'),ref,atol=2e-12,rtol=1e-12)
            self.assertFalse(np.allclose(op.bind(vs),op.bind([vs[1],vs[0],vs[2]])))
            with self.assertRaises(ValueError): op.bind(vs,order=[0,0,2])

    def test_fast_direct_scatter(self):
        rng=np.random.default_rng(815)
        for width in (1,32,63,512):
            op=TensorSketch.create(24,16,width,815)
            cache=CachedPairScatter(op)
            self.assertEqual(cache.additional_bytes,24*16*8)
            with self.assertRaises((AttributeError,TypeError)): cache._indices=()
            with self.assertRaises(ValueError): cache._indices.setflags(write=True)
            for s in (0,1,2,8,16):
                a=rng.normal(size=24);b=rng.normal(size=16)
                a[s:]=0;b[s:]=0
                ref=op.bind(a,b,'outer')
                for mode in ('event','dense','fft','direct'):
                    np.testing.assert_allclose(op.bind_fast(a,b,mode),ref,atol=2e-12,rtol=1e-12)
                np.testing.assert_array_equal(cache.bind(a,b),ref)
                receipt=op.receipt(a,b,'direct')
                np.testing.assert_array_equal(receipt.value,op.bind_fast(a,b,'direct'))
                nnz_a,nnz_b=int(np.count_nonzero(a)),int(np.count_nonzero(b))
                self.assertEqual(receipt.products,nnz_a*nnz_b)
                self.assertEqual(receipt.pair_address_terms,receipt.products)
                self.assertEqual(receipt.pair_index_bytes_lower_bound,8*receipt.products)
                self.assertEqual(receipt.source_sign_terms,nnz_a+nnz_b)
                self.assertEqual(receipt.diagnostic_count_terms,nnz_a+nnz_b)
            with self.assertRaises(ValueError): CachedPairScatter(op,max_pair_count=5)

    def test_count_sketch_dtype_stable_on_silence(self):
        op=TensorSketch.create(24,16,512,1)
        for a,b in ((np.zeros(24),np.zeros(16)),(np.ones(24),np.zeros(16)),(np.ones(24),np.ones(16))):
            x,y,_,_=op.count_sketches(a,b)
            self.assertEqual(x.dtype,np.dtype('float64'))
            self.assertEqual(y.dtype,np.dtype('float64'))
            np.testing.assert_array_equal(op.bind_fast(a,b,'dense'),op.bind_fast(a,b,'direct'))

if __name__=='__main__':
    unittest.main()
