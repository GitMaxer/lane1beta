"""Detached AGN invariants; no live owner or native tick claim."""
import unittest
import numpy as np

from .agn import AGNEncoder, SparseEventCodec, LANES, DEPS


class AGNTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
        self.e=AGNEncoder(19)
        self.fs=tuple(self.rng.normal(size=w).astype(np.float32) for w in (24,24,16))

    def test_role_frame_and_complete_plane_inverse(self):
        self.assertEqual(LANES,("object","relation","context","object-relation","object-context","relation-context","object-relation-context"))
        for widths in ((24,24,16),(22,22,20),(64,64,64),(8,16,40)):
            fs=tuple(self.rng.normal(size=w).astype(np.float32) for w in widths)
            frozen=tuple(f.tobytes() for f in fs)
            frame=self.e.encode(fs)
            self.assertEqual(frame.values.shape,(7,64))
            self.assertTrue(all(frame.active))
            self.assertEqual(frame.computed_bindings,5)
            self.assertEqual(frame.widths,widths)
            self.assertEqual(frame.epoch,0)
            for i,dep in enumerate(DEPS):
                np.testing.assert_allclose(self.e.unbind(frame,i,fs),fs[dep[0]],atol=2e-6,rtol=3e-7)
                np.testing.assert_allclose(np.linalg.norm(frame.values[i]),np.linalg.norm(fs[dep[0]]),atol=2e-6,rtol=3e-7)
            self.assertEqual(frozen,tuple(f.tobytes() for f in fs))
            self.assertEqual(frame.values.dtype,np.float32)
            with self.assertRaises(ValueError):
                frame.values.setflags(write=True)
            with self.assertRaises(ValueError):
                frame.orientation.setflags(write=True)
        self.assertEqual(self.e.epoch,0)

    def test_spatial_typing_and_local_dependency(self):
        f=self.e.encode(self.fs)
        changed=self.fs[0],self.fs[1]+self.rng.normal(size=24),self.fs[2]
        other=self.e.encode(changed)
        for i,dep in enumerate(DEPS):
            self.assertEqual(np.array_equal(f.values[i],other.values[i]),1 not in dep)
        swapped=self.e.encode((self.fs[1],self.fs[0],self.fs[2]))
        self.assertFalse(np.allclose(f.values[3],swapped.values[3]))
        bad=self.e.unbind(f,3,changed)
        self.assertFalse(np.allclose(bad,self.fs[0]))

    def test_active_only_computation_and_gain_separation(self):
        full=self.e.encode(self.fs)
        masked=self.e.encode(self.fs,active_roles=(0,2),gains=(.4,1,.6,1,.8,1,1))
        self.assertEqual(masked.active,(True,False,True,False,True,False,False))
        self.assertEqual(masked.computed_bindings,1)
        for i in range(7):
            if masked.active[i]:
                np.testing.assert_array_equal(masked.values[i],full.values[i])
                np.testing.assert_allclose(masked.current[i],full.values[i]*masked.gains[i])
            else:
                self.assertEqual(masked.gains[i],0.)
                self.assertFalse(np.any(masked.values[i]))
        only=self.e.encode(self.fs,active_lanes=(6,))
        self.assertEqual(only.computed_bindings,2)
        self.assertEqual(only.active,(False,False,False,False,False,False,True))
        np.testing.assert_array_equal(only.values[6],full.values[6])
        missing=self.e.encode((self.fs[0],np.zeros(24),self.fs[2]))
        self.assertEqual(missing.active,masked.active)
        with self.assertRaises(ValueError):
            self.e.decode_role(masked,1)
        with self.assertRaises(ValueError):
            self.e.encode(self.fs,gains=(1,1,1,1,1,1,2))
        with self.assertRaises(ValueError):
            self.e.encode((self.fs[0],np.ones(23),self.fs[2]))

    def test_causal_orientation_update_inverse_and_freeze(self):
        before=self.e.orientation.tobytes()
        f=self.e.encode(self.fs)
        f2=self.e.encode(self.fs)
        self.assertEqual(before,self.e.orientation.tobytes())
        self.e.observe(f,chemistry=0.5,observed_lanes=(0,))
        self.assertEqual(self.e.epoch,1)
        self.assertTrue(np.any(self.e.orientation[0]!=f.orientation[0]))
        self.assertLessEqual(float(np.max(np.abs(self.e.orientation[0]-f.orientation[0]))),0.05+1e-7)
        np.testing.assert_array_equal(self.e.orientation[1:],f.orientation[1:])
        np.testing.assert_allclose(self.e.decode_role(f,0),self.fs[0],atol=2e-6)
        with self.assertRaises(ValueError):
            self.e.observe(f2)
        nxt=self.e.encode(self.fs)
        self.e.observe(nxt,chemistry=0)
        np.testing.assert_array_equal(self.e.orientation,nxt.orientation)
        with self.assertRaises(ValueError):
            AGNEncoder(19).observe(self.e.encode(self.fs))

    def test_adaptive_orientation_reduces_axis_sparse_loss(self):
        e=AGNEncoder(21,orientation_rate=.2,max_step=.2)
        x=np.tile(np.array([1.,1.],np.float32),32)
        fs=(x,np.zeros(64),np.zeros(64))
        baseline=e.encode(fs)
        codec=SparseEventCodec(levels=127)
        def err(f):
            y=codec.encode(f,budget=32).reconstruct()
            return np.linalg.norm(e.decode_role(f,0,values=y)-x)**2/np.linalg.norm(x)**2
        before=err(baseline)
        for _ in range(24):
            e.observe(e.encode(fs))
        after=err(e.encode(fs))
        self.assertLess(after,before*.05)
        self.assertLess(after,1e-4)
        self.assertGreater(before,.05)

    def test_event_budget_signed_latency_and_packet_bytes(self):
        frame=self.e.encode(self.fs,gains=(.2,.3,.4,.5,.6,.7,.8))
        codec=SparseEventCodec(levels=15,min_per_lane=1)
        packet=codec.encode(frame,budget=64)
        other=codec.encode(frame,budget=64)
        np.testing.assert_array_equal(packet.addresses,other.addresses)
        np.testing.assert_array_equal(packet.levels,other.levels)
        self.assertLessEqual(packet.events,64)
        self.assertTrue(np.all(packet.event_mask))
        self.assertEqual(packet.payload_nbytes,packet.events*3+28)
        self.assertLess(packet.wire_nbytes,frame.values.nbytes)
        self.assertGreaterEqual(packet.rate_pulses,packet.events)
        self.assertEqual(len(np.unique(packet.addresses)),packet.events)
        a,p,d=packet.latency_events()
        np.testing.assert_array_equal(p*(15-d.astype(np.int16)),packet.levels)
        reconstructed=packet.reconstruct()
        self.assertEqual(np.count_nonzero(reconstructed),packet.events)
        np.testing.assert_allclose(packet.reconstruct(weighted=True),reconstructed*np.array(frame.gains)[:,None])
        with self.assertRaises(ValueError):
            packet.addresses.setflags(write=True)
        with self.assertRaises(ValueError):
            codec.encode(frame,budget=6)
        empty=codec.encode(self.e.encode(self.fs,active_lanes=()),budget=32)
        self.assertEqual(empty.events,0)
        self.assertFalse(np.any(empty.reconstruct()))
        binary=SparseEventCodec(levels=1).encode(frame,budget=64)
        self.assertEqual(binary.rate_pulses,binary.events)
        self.assertTrue(np.all(np.abs(binary.levels)==1))

    def test_global_control_is_energy_topk_and_deterministic(self):
        f=self.e.encode(self.fs)
        binary=SparseEventCodec(levels=127,min_per_lane=0)
        packet=binary.encode(f,budget=40)
        expected=np.argsort(-np.abs(f.values.ravel()),kind="stable")[:40]
        np.testing.assert_array_equal(packet.addresses,np.sort(expected))
        with self.assertRaises(ValueError):
            binary.encode(f,budget=449)
        z=np.repeat(np.eye(7,64)[None,:,:],1,axis=0)[0]
        p=binary.encode_values(z,budget=0)
        self.assertEqual(p.events,0)
        self.assertFalse(np.any(p.event_mask))


if __name__=="__main__":
    unittest.main()
