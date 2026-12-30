"""Exact equivalence to frozen R11 reference for actual packed sparse modes."""
import contextlib,importlib.util,sys,unittest
from pathlib import Path
import numpy as np
from typed_geometry import sha
from packed_bridge_v13 import PackedBridge,Shape,byte_sha
P=Path(__file__).resolve().parent.parent/'blue_hmce_research'/'transition_bridge.py'
PIN='904f87f7a7f572b9f5987ea9eb190656dec5cb66f36de4e5f03da2c524e70f8a'
def reference_module():
    assert sha(P.read_bytes())==PIN
    spec=importlib.util.spec_from_file_location('r11_v13_pinned_reference',P);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
@contextlib.contextmanager
def ref_shape(s):
    m=reference_module();m.NIN=s.nin;m.NOUT=s.nout;m.WIDTH=s.width;m.RANK=s.rank;yield m
def assert_state(a,b):
    for k in ('support','val','corr'):
        assert getattr(a,k).dtype==getattr(b,k).dtype and byte_sha(getattr(a,k))==byte_sha(getattr(b,k)),k
    assert (a.n,a.replacements,a.total_ops)==(b.n,b.replacements,b.total_ops),'actual counts'
    assert byte_sha(a.matrix())==byte_sha(b.matrix()),'represented matrix'
class T(unittest.TestCase):
    def test_exact_state_trajectory(self):
        for s in (Shape(),Shape(64,64,10),Shape(256,32,12)):
            for mode in ('fixed','adaptive'):
                with ref_shape(s)as m:
                    a=m.Bridge(mode,8001);b=PackedBridge(mode,8001,s)
                    assert_state(a,b);r=np.random.default_rng(16)
                    for i in range(32):
                        x=r.normal(size=s.nin);y=r.normal(size=s.nout)
                        self.assertEqual(byte_sha(a.predict(x)),byte_sha(b.predict(x)))
                        self.assertEqual(a.update(x,y),b.update(x,y))
                        if i%4==0:self.assertEqual(a.adapt(True),b.adapt(True))
                        assert_state(a,b)
    def test_exact_batch_and_dtype(self):
        s=Shape(64,64,10)
        with ref_shape(s)as m:
            a=m.Bridge('adaptive',61);b=PackedBridge('adaptive',61,s);r=np.random.default_rng(63)
            for _ in range(12):
                x=r.normal(size=s.nin);y=r.normal(size=s.nout);a.update(x,y);b.update(x,y)
            for dtype in (np.float32,np.float64):
                for batch in (1,2,64,128):
                    X=r.normal(size=(batch,s.nin)).astype(dtype)
                    self.assertEqual(byte_sha(np.stack([a.predict(x)for x in X])),byte_sha(b.predict_batch(X)))
            assert_state(a,b)
    def test_reallocation_ties_and_threshold(self):
        s=Shape(8,3,3)
        with ref_shape(s)as m:
            a=m.Bridge('adaptive',7);b=PackedBridge('adaptive',7,s)
            # All absent candidates tie. Original max selects smallest absent j.
            a.support[:]=[[6,2,5],[1,3,0],[5,4,0]];a.val[:]=[[-.01,.01,.02],[.025,-.03,.04],[.026,.03,.04]]
            a.corr[:]=2.
            np.put_along_axis(a.corr,a.support,0.,axis=1)
            for k in ('support','val','corr'):getattr(b,k)[:]=getattr(a,k)
            aa=a.adapt(True);bb=b.adapt(True);self.assertEqual(aa,bb)
            self.assertEqual(aa['changes'],[(0,6,0,-.01),(1,1,2,.025)])
            assert_state(a,b)
            self.assertEqual(a.adapt(False),b.adapt(False))
    def test_zero_gradient_same_failure(self):
        s=Shape();x=np.ones(s.nin);y=np.zeros(s.nout)
        with ref_shape(s)as m:
            a=m.Bridge('fixed',2);b=PackedBridge('fixed',2,s)
            for z in (a,b):
                with self.assertRaises(RuntimeError):z.update(x,y)
            assert_state(a,b)
    def test_no_matrix_alias_and_workspace_release(self):
        b=PackedBridge('adaptive',2);x=np.ones(b.shape.nin);y=np.ones(b.shape.nout);b.update(x,y)
        d=byte_sha(b.matrix());m=b.matrix();m.fill(999.)
        self.assertEqual(d,byte_sha(b.matrix()));self.assertGreater(b.bytes()['temporary_workspace_bytes'],0);b.release_workspace()
        self.assertEqual(b.bytes()['temporary_workspace_bytes'],0);self.assertEqual(d,byte_sha(b.matrix()))
    def test_tiled_large_batch_exact(self):
        s=Shape(1024,256,32)
        with ref_shape(s)as m:
            a=m.Bridge('fixed',271);b=PackedBridge('fixed',271,s);r=np.random.default_rng(7)
            x=r.normal(size=s.nin);y=r.normal(size=s.nout);self.assertEqual(a.update(x,y),b.update(x,y))
            X=r.normal(size=(256,s.nin))
            self.assertEqual(byte_sha(np.stack([a.predict(x)for x in X])),byte_sha(b.predict_batch(X)))
            assert_state(a,b)
if __name__=='__main__':unittest.main()
