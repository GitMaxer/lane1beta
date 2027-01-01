"""Contract tests for algebra, role locality, spike-time events and loss bounds."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.blue_operator_engine.phasors import (
    PhasePermutation, SpikeEvents, decode_events, encode_events,
    fit_phase_permutation, pack_complex, unpack_real)


class TestPhasors(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.z = self.rng.normal(size=(4, 3, 16)) + 1j*self.rng.normal(size=(4, 3, 16))

    def op(self, gain=1):
        return PhasePermutation(self.rng.permutation(16), self.rng.uniform(-np.pi, np.pi, 16), gain)

    def test_packed_real_dimensions(self):
        packed = pack_complex(self.z)
        self.assertEqual(packed.shape, (4,3,32))
        np.testing.assert_array_equal(unpack_real(packed), self.z)
        a = self.op()
        np.testing.assert_allclose(unpack_real(a.apply_real(packed)), a.apply(self.z), atol=1e-14)
        with self.assertRaises(ValueError):
            a.apply_real(np.ones(31))

    def test_inverse_and_composition(self):
        a,b = self.op(np.linspace(.5, 1.5, 16)), self.op(np.linspace(1.2,2,16))
        composed = a.then(b)
        np.testing.assert_allclose(composed.apply(self.z), b.apply(a.apply(self.z)), atol=1e-13)
        np.testing.assert_allclose(composed.inverse().apply(composed.apply(self.z)), self.z, atol=1e-13)
        np.testing.assert_allclose(a.inverse().apply(a.apply(self.z)), self.z, atol=1e-13)

    def test_noncommutative_and_unitary(self):
        a,b = self.op(),self.op()
        ab = a.then(b).apply(self.z)
        ba = b.then(a).apply(self.z)
        self.assertGreater(np.linalg.norm(ab-ba), 1.0)
        x = self.z.reshape(-1,16)
        y = a.apply(x)
        np.testing.assert_allclose(x@x.conj().T, y@y.conj().T, atol=1e-12)

    def test_role_locality(self):
        x = self.rng.normal(size=(4,64))
        a = self.op()
        # 24/24/16 proposed C layout; object unchanged by relation-local op.
        op = PhasePermutation(a.permutation[:12].argsort(), a.phase[:12])
        y = x.copy()
        y[:,24:48] = op.apply_real(y[:,24:48])
        np.testing.assert_array_equal(x[:,:24], y[:,:24])
        np.testing.assert_array_equal(x[:,48:], y[:,48:])

    def test_fit_holdout(self):
        g = np.linspace(.7,1.3,16)
        op = self.op(g)
        x, h = self.z[:2], self.z[2:]
        fit = fit_phase_permutation(x, op.apply(x), op.permutation, fit_gain=True)
        np.testing.assert_allclose(fit.apply(h), op.apply(h), atol=1e-13)
        with self.assertRaises(ValueError):
            fit_phase_permutation(np.zeros((3,16)), np.ones((3,16)), np.arange(16))

    def test_reject_invalid(self):
        for p,g in (([0,0],[1,1]), ([0,1],[0,2]), ([0,1],[1,np.inf]), ([0,1],[-1,1]), ([0,1],[1+2j,1])):
            with self.assertRaises(ValueError):
                PhasePermutation(p, [0,0], g)
        with self.assertRaises(ValueError):
            encode_events(np.array([1+1j]), 3, 4)
        with self.assertRaises(ValueError):
            encode_events(np.array([1]), bins=1)
        with self.assertRaises(ValueError):
            SpikeEvents((2,), 4, np.array([0,0]),np.array([1,2]))
        with self.assertRaises(ValueError):
            PhasePermutation([0,1],[.1,0]).apply_events(encode_events(np.ones(2), bins=16))

    def test_timing_bound_unit(self):
        z = np.exp(1j*self.rng.uniform(-np.pi,np.pi,(7,16)))
        for bins in [4,8,16,32,64,127]:
            recovered = decode_events(encode_events(z,bins))
            angular = abs(np.angle(recovered*np.conj(z)))
            self.assertLessEqual(angular.max(),np.pi/bins+1e-14)
            self.assertLessEqual(abs(recovered-z).max(),2*np.sin(np.pi/(2*bins))+1e-14)

    def test_amplitude_quantization_and_silence(self):
        z = .8*self.z/abs(self.z).max()
        z[0,:] = 0
        e = encode_events(z,32,6)
        d = decode_events(e)
        np.testing.assert_array_equal(d[0,:], 0)
        self.assertLessEqual(abs(abs(d)-abs(z)).max(),1/(2*(2**6-1))+1e-14)
        self.assertLess(e.count,z.size)
        phase_only = decode_events(encode_events(z,32))
        self.assertGreater(abs(abs(phase_only)-abs(z)).max(),.2)

    def test_exact_discrete_event_inverse(self):
        z = self.z / abs(self.z).max()
        z[:,1,:8] = 0
        bins = 32
        e = encode_events(z,bins,8)
        phase_bins = self.rng.integers(-bins,bins,16)
        a = PhasePermutation(self.rng.permutation(16),2*np.pi*phase_bins/bins)
        transformed = a.apply_events(e)
        recovered = a.inverse().apply_events(transformed)
        np.testing.assert_array_equal(recovered.indices,e.indices)
        np.testing.assert_array_equal(recovered.time_bins,e.time_bins)
        np.testing.assert_array_equal(recovered.amplitude_codes,e.amplitude_codes)
        np.testing.assert_allclose(decode_events(transformed),a.apply(decode_events(e)),atol=2e-14)
        self.assertEqual(e.count,transformed.count)

    def test_compiled_phase_and_events(self):
        a = PhasePermutation(self.rng.permutation(16), 2*np.pi*self.rng.integers(32,size=16)/32)
        compiled = a.compile(32)
        np.testing.assert_allclose(compiled.apply(self.z), a.apply(self.z), atol=1e-14)
        ev=encode_events(self.z/abs(self.z).max(),32,8)
        out=a.apply_events(ev); fast=compiled.apply_events(ev)
        for key in ("indices","time_bins","amplitude_codes"):
            np.testing.assert_array_equal(getattr(out,key),getattr(fast,key))
        with self.assertRaises(ValueError):
            a.permutation.setflags(write=True)
        with self.assertRaises(ValueError):
            compiled.apply_events(encode_events(self.z,16))

    def test_event_composition(self):
        e = encode_events(self.z/abs(self.z).max(),64,6)
        a = PhasePermutation(self.rng.permutation(16), 2*np.pi*self.rng.integers(64,size=16)/64)
        b = PhasePermutation(self.rng.permutation(16), 2*np.pi*self.rng.integers(64,size=16)/64)
        c = a.then(b)
        ab, ba = b.apply_events(a.apply_events(e)), a.apply_events(b.apply_events(e))
        c_e = c.apply_events(e)
        np.testing.assert_array_equal(ab.time_bins,c_e.time_bins)
        np.testing.assert_array_equal(ab.indices,c_e.indices)
        self.assertGreater(np.count_nonzero(ab.time_bins != ba.time_bins),0)


if __name__ == "__main__":
    unittest.main()
