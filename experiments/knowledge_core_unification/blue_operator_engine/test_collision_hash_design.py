import unittest
import numpy as np
from .tensor_sketch import TensorSketch
from .collision_hash_design import roles,outer_blocks,outer_full,balanced_hash,injective_hash,hash_scalar,apply_hash,optimize,occupancy,make_candidate,ReserveGeneration,WIDTHS

class CollisionHashTests(unittest.TestCase):
    def setUp(self):self.rng=np.random.default_rng(14091);self.frames=self.rng.normal(size=(12,64))
    def test_exact_hash_scatter_vs_independent_outer(self):
        x,y,_=roles(self.frames);z=outer_blocks(self.frames)[0];op=balanced_hash(24,24,128,self.rng)
        ref=np.stack([op.bind(a,b,'outer')for a,b in zip(x,y)]);self.assertEqual(apply_hash(op,z).tobytes(),ref.tobytes())
    def test_mixed_radix_flat_balanced_global(self):
        op=balanced_hash(24,24,128,self.rng);o=occupancy(op);self.assertEqual(o['occupied'],128);self.assertEqual(o['max_bucket'],5)
        # 384 terms <512 bins, exactly injective when pair width permits.
        z=balanced_hash(24,16,512,self.rng);self.assertEqual(occupancy(z)['colliding_coordinate_pairs'],0)
    def test_fit_optimization_monotone_and_frozen(self):
        z=outer_blocks(self.frames)[0]
        for objective in ('support','covariance'):
            op,info=optimize(z,24,24,128,14091,objective=objective,steps=12,restarts=2)
            self.assertTrue(all(x['final'][0]<=x['initial'][0]for x in info['trials']));self.assertFalse(op.left_hash.flags.writeable)
    def test_all_candidates_equal_total_output(self):
        for n in ('random','balanced','support','covariance','multi2','multi4','orthogonal','pca','flat_top'):
            model,_=make_candidate(n,self.frames,WIDTHS[256],14091,steps=8,restarts=1);z=model.encode(self.frames)
            self.assertEqual(z.shape,(12,256));self.assertEqual(model.width,256);self.assertTrue(np.isfinite(z).all())
    def test_reserve_append_old_bitwise_and_new_nonzero(self):
        a=np.zeros((4,64));a[:,[0,24,48]]=1;b=np.zeros((4,64));b[:,[8,32,56]]=1
        base,_=make_candidate('balanced',a,(112,56,56),14091);r=ReserveGeneration.initial(base,256,(16,8,8),a);old=r.encode(a).tobytes();before=r.encode(b);r2,added=r.append(b)
        self.assertEqual(sum(map(len,added)),3);self.assertEqual(r2.encode(a).tobytes(),old);self.assertEqual(r.base.pin,r2.base.pin);self.assertEqual(r2.serial,1);self.assertNotEqual(before.tobytes(),r2.encode(b).tobytes());self.assertFalse(r2.indices[0].flags.writeable)
        c=np.zeros((4,64));c[:,[9,33,57]]=1;r3,extra=r2.append(c);self.assertEqual(r3.encode(a).tobytes(),old);self.assertEqual(r3.encode(b).tobytes(),r2.encode(b).tobytes());self.assertGreater(sum(map(len,extra)),0)
    def test_dense_admission_refuses_residual(self):
        base,_=make_candidate('balanced',self.frames,(112,56,56),14091);old=ReserveGeneration.initial(base,256,(16,8,8),self.frames);new,added=old.append(self.rng.normal(size=(4,64)))
        self.assertEqual(sum(map(len,added)),0);self.assertEqual(old.serial,new.serial);self.assertEqual(new.encode(self.frames).tobytes(),old.encode(self.frames).tobytes());self.assertEqual(new.base.pin,old.base.pin)
    def test_injective_guards_survive_fit_search(self):
        z=outer_blocks(self.frames)[0]
        for balanced in (False,True):
            op=injective_hash(24,24,128,self.rng,balanced=balanced);self.assertEqual(len(set(op.left_hash)),24);self.assertEqual(len(set(op.right_hash)),24)
        for obj in ('support','covariance'):
            op,_=optimize(z,24,24,128,14091,objective=obj,steps=24,restarts=2,injective=True)
            self.assertEqual(len(set(op.left_hash)),24);self.assertEqual(len(set(op.right_hash)),24)
            self.assertTrue(np.allclose(apply_hash(op,z),np.stack([op.bind(a,b,'outer')for a,b in zip(*roles(self.frames)[:2])]),rtol=0,atol=1e-12))
    def test_injective_not_universal_rank_and_duplicate_guaranteed_alias(self):
        left=np.r_[0,32,np.arange(1,23)];right=np.r_[0,32,np.arange(1,15)];signL=np.ones(24,dtype=np.int8);signR=np.ones(16,dtype=np.int8)
        op=TensorSketch(left,right,signL,signR,64);a=np.zeros(24);a[:2]=1
        v=np.stack([op.bind(a,e,'outer')for e in np.eye(16)])
        self.assertEqual(len(set(left)),24);self.assertEqual(len(set(right)),16)
        self.assertEqual(v[0].tobytes(),v[1].tobytes());self.assertLess(np.linalg.matrix_rank(v),16)
        right=right.copy();right[1]=right[0];signR[1]=-1;bad=TensorSketch(left,right,signL,signR,64)
        x=self.rng.normal(size=24);b=np.stack([bad.bind(x,e,'outer')for e in np.eye(16)])
        np.testing.assert_array_equal(b[0],-b[1]);self.assertLess(np.linalg.matrix_rank(b),16)
if __name__=='__main__':unittest.main()
