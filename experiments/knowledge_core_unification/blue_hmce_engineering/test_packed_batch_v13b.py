import unittest,numpy as np
from packed_bridge_v13 import Shape,byte_sha,PackedBridge
from packed_batch_v13b import BoundedBatchBridge,TILE_BYTES
from test_packed_bridge_v13 import ref_shape,assert_state
class T(unittest.TestCase):
    def test_exact_fresh_shapes_dtypes_and_bounded_dispatch(self):
        for s in (Shape(48,16,8),Shape(64,64,10),Shape(128,128,12),Shape(768,128,16),Shape(1536,384,20),Shape(2048,512,24)):
            with ref_shape(s)as ref:
                a=ref.Bridge('adaptive',8611);b=BoundedBatchBridge('adaptive',8611,s)
                rng=np.random.default_rng(s.nin);x=rng.normal(size=s.nin);y=rng.normal(size=s.nout)
                self.assertEqual(a.update(x,y),b.update(x,y));self.assertEqual(a.adapt(True),b.adapt(True));assert_state(a,b)
                for dtype in (np.float32,np.float64):
                    for n in (1,64,129):
                        X=rng.normal(size=(n,s.nin)).astype(dtype)
                        self.assertEqual(byte_sha(np.stack([a.predict(z)for z in X])),byte_sha(b.predict_batch(X)))
                        p=b.batch_policy(X)
                        if p['policy']=='packed_tiled_inplace':self.assertLessEqual(p['rows_per_tile']*p['row_bytes'],TILE_BYTES)
    def test_zero_empty_and_negative_zero_exact(self):
        b=BoundedBatchBridge('fixed',33,Shape(64,64,10))
        X=np.full((64,64),-0.,dtype=np.float64)
        self.assertEqual(byte_sha(b.predict_batch(X)),byte_sha(np.stack([b.predict(x)for x in X])))
        self.assertEqual(b.predict_batch(np.zeros((0,64))).shape,(0,64))
if __name__=='__main__':unittest.main()
