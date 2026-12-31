"""HMT-64 mathematical/source contracts; no checkpoint or generation claim."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ziwago.core import harmonic_microzones as h


def random_bins(seed, n):
    rng = np.random.default_rng(seed)
    return np.argsort(rng.random((n, 8, 256)), axis=-1)[..., :5]


def paired(name, before, shift, mask=None):
    if mask is None:
        mask = np.ones(before.shape[:2], dtype=bool)
    return h.PairBatch(tuple(f"{name}-{i}" for i in range(len(before))),
                       before, h.shift_bins(before, shift), mask)


class HarmonicMicrozoneTests(unittest.TestCase):
    def setUp(self):
        self.bins = random_bins(19, 13)
        self.shifts = np.array([3, -17, 0, 5, 65, 255, 258, -256])

    def test_basis_and_parseval(self):
        np.testing.assert_allclose(h._BASIS.T @ h._BASIS, np.eye(8), atol=2e-15, rtol=0)
        x = h.encode(self.bins)
        np.testing.assert_array_less((x * x).sum(axis=-1), 5 - 25/256 + 1e-12)

    def test_shift_equivariance_all_256_keys(self):
        b = self.bins[:2]
        x = h.encode(b)
        for k in range(256):
            s = np.full(8, k)
            actual = h.rotate(x, s)
            expected = h.encode(h.shift_bins(b, s))
            np.testing.assert_allclose(actual, expected, atol=6e-16, rtol=0)

    def test_cross_module_isolation_and_norm(self):
        x = h.encode(self.bins, dtype=np.float32)
        s = np.zeros(8, dtype=np.int64)
        s[2] = 37
        y = h.rotate(x, s)
        rest = [0, 1, 3, 4, 5, 6, 7]
        self.assertEqual(y[:, rest].tobytes(), x[:, rest].tobytes())
        np.testing.assert_allclose(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1),
                                   atol=1e-7, rtol=2e-7)
        z = self.bins.copy()
        z[:, 2] = random_bins(89, len(z))[:, 2]
        self.assertEqual(h.encode(z)[:, rest].tobytes(), h.encode(self.bins)[:, rest].tobytes())

    def test_rotation_group_and_inverse(self):
        x = h.encode(self.bins)
        original = x.copy()
        s = self.shifts
        t = -3 * s + 5
        np.testing.assert_allclose(h.rotate(h.rotate(x, s), t), h.rotate(x, s+t), atol=8e-16, rtol=0)
        np.testing.assert_allclose(h.unrotate(h.rotate(x, s), s), x, atol=8e-16, rtol=0)
        self.assertEqual(x.tobytes(), original.tobytes())
        self.assertEqual(h.rotate(x, np.full(8, 256)).tobytes(), x.tobytes())
        x[0, 0, 0] = -0.0
        self.assertEqual(h.rotate(x, np.zeros(8, dtype=int)).tobytes(), x.tobytes())

    def test_set_order_and_batch(self):
        x = h.encode(self.bins)
        self.assertEqual(h.encode(self.bins[..., ::-1]).tobytes(), x.tobytes())
        np.testing.assert_array_equal(x, np.stack([h.encode(b) for b in self.bins]))
        self.assertEqual(h.encode(self.bins[:0]).shape, (0, 8, 8))
        bigger = np.broadcast_to(self.bins[0], (1025, 8, 5))
        self.assertEqual(h.encode(bigger).shape, (1025, 8, 8))
        self.assertEqual(h.encode(bigger)[-1].tobytes(), x[0].tobytes())

    def test_overlap_enclosure_and_alias(self):
        q, r = self.bins[0], self.bins
        lo, hi = h.overlap_bounds(h.encode(q), h.encode(r))
        truth = h.sparse_overlap(q, r)
        self.assertTrue(np.all(lo <= truth))
        self.assertTrue(np.all(truth <= hi))
        # Two distinct five-bin sets: a translated four-point orbit is
        # invisible to the 1/47/90 frequencies and repeats for frequency 16.
        a = np.tile([0, 64, 128, 192, 7], (8, 1))
        b = np.tile([16, 80, 144, 208, 7], (8, 1))
        np.testing.assert_allclose(h.encode(a), h.encode(b), atol=4e-16, rtol=0)
        np.testing.assert_array_equal(h.sparse_overlap(a, b), np.ones(8))
        np.testing.assert_array_equal(h.sparse_overlap(a, a), np.full(8, 5))
        lo, hi = h.overlap_bounds(h.encode(a), h.encode(b))
        self.assertTrue(np.all((lo <= 1) & (hi >= 5)))

    def test_calibration_exact_and_selective(self):
        train = paired("fit", self.bins[:6], self.shifts)
        held = paired("hold", self.bins[6:], self.shifts)
        law = h.calibrate_transport(train, held)
        self.assertEqual(tuple(e.shift for e in law.modules), tuple(self.shifts % 256))
        self.assertTrue(all(e.status == "qualified" for e in law.modules))
        self.assertEqual(law.min_overlap, 5)
        fresh = random_bins(999, 8)
        x = h.encode(fresh)
        only = np.zeros(8, dtype=int)
        only[4] = self.shifts[4]
        np.testing.assert_allclose(law.apply(x, modules=[4]),
                                   h.encode(h.shift_bins(fresh, only)), atol=5e-16, rtol=0)

    def test_missing_and_disagreeing_roles_refuse(self):
        train = paired("fit", self.bins[:6], self.shifts)
        mask = np.ones((7, 8), dtype=bool)
        mask[:, 0] = False
        held = paired("hold", self.bins[6:], self.shifts + np.eye(8, dtype=int)[1], mask)
        a, b = held.before.copy().astype(int), held.after.copy().astype(int)
        a[:, 0] = -1
        b[:, 0] = -1
        law = h.calibrate_transport(train, h.PairBatch(held.ids, a, b, mask))
        self.assertEqual(law.modules[0].status, "insufficient_validation")
        self.assertEqual(law.modules[1].status, "heldout_disagreement")
        self.assertTrue(all(e.status == "qualified" for e in law.modules[2:]))
        self.assertIsNone(law.modules[0].shift)
        for m in (0, 1):
            with self.assertRaises(ValueError):
                law.apply(h.encode(self.bins), modules=[m])
        with self.assertRaises(ValueError):
            h.calibrate_transport(train, train)

    def test_mixed_fit_and_random_negative(self):
        a = self.bins[:6]
        b = h.shift_bins(a, self.shifts)
        b[0, 2] = h.shift_bins(a[0], self.shifts + 1)[2]
        train = h.PairBatch(tuple(f"mix-{i}" for i in range(6)), a, b, np.ones((6, 8), bool))
        held = paired("hold", self.bins[6:], self.shifts)
        law = h.calibrate_transport(train, held)
        self.assertEqual(law.modules[2].status, "inconsistent_fit")
        random = h.PairBatch(train.ids, a, random_bins(99, 6), train.observed)
        law = h.calibrate_transport(random, held)
        self.assertFalse(any(e.status == "qualified" for e in law.modules))

    def test_explicit_approximate_acquisition(self):
        def noisy(name, a):
            b = h.shift_bins(a, self.shifts).astype(int)
            for i in range(len(b)):
                for m in range(8):
                    b[i, m, 0] = next(j for j in range(256) if j not in b[i,m])
            return h.PairBatch(tuple(f"{name}-{i}" for i in range(len(a))), a, b,
                               np.ones((len(a), 8), bool))
        train, held = noisy("fit", self.bins[:6]), noisy("hold", self.bins[6:])
        self.assertFalse(any(e.status == "qualified" for e in h.calibrate_transport(train,held).modules))
        law = h.calibrate_transport(train, held, min_overlap=4)
        self.assertTrue(all(e.status == "qualified" for e in law.modules))
        self.assertEqual(law.min_overlap, 4)

    def test_event_clock_recurrence_energy_and_silence(self):
        old = h.initial_trace()
        x = h.encode(self.bins[0])
        full = np.ones(8, dtype=bool)
        rho = np.full(8, .8)
        first, _ = h.advance_trace(old, 1, source=x, observed=full,
                                  retention=rho, injection=np.ones(8))
        np.testing.assert_array_equal(first.coordinates, x)
        # Missing input does not inject; observed silence additionally
        # damps the block. Three elapsed ticks, not three presentations.
        source = np.full((8, 8), np.nan)
        mask = np.zeros(8, dtype=bool)
        mask[0] = True
        source[0] = 0
        gains = np.zeros(8)
        gains[0] = .4
        second, receipt = h.advance_trace(first, 4, source=source, observed=mask,
                                          retention=rho, injection=gains)
        np.testing.assert_allclose(second.coordinates[1:], x[1:] * .8**3)
        np.testing.assert_allclose(second.coordinates[0], x[0] * .8**3 * .6)
        self.assertEqual(receipt.elapsed_ticks, 3)
        self.assertEqual(receipt.observed, (True,) + (False,) * 7)
        self.assertEqual(first.coordinates.tobytes(), x.tobytes())
        with self.assertRaises(ValueError):
            h.advance_trace(first, 1, source=x, observed=full,
                            retention=rho, injection=gains)
        with self.assertRaises(ValueError):
            h.advance_trace(first, 2, source=x, observed=~full,
                            retention=rho, injection=gains)

    def test_qualified_recurrence_transport_and_contraction(self):
        law = h.calibrate_transport(paired("fit", self.bins[:6], self.shifts),
                                    paired("held", self.bins[6:], self.shifts))
        x = h.encode(self.bins[0])
        prev = h.HarmonicTrace(1, x)
        mask = np.zeros(8, bool)
        nxt, rec = h.advance_trace(prev, 3, source=np.full((8,8), np.nan),
                                   observed=mask, retention=np.ones(8),
                                   injection=np.zeros(8), law=law, modules=[3])
        self.assertEqual(rec.transported_modules, (3,))
        expected = law.apply(x, modules=[3])
        np.testing.assert_array_equal(nxt.coordinates, expected)
        self.assertEqual(nxt.coordinates[[0,1,2,4,5,6,7]].tobytes(),
                         x[[0,1,2,4,5,6,7]].tobytes())
        rng = np.random.default_rng(42)
        for t in range(4, 104):
            stimulus = h.encode(self.bins[t % len(self.bins)])
            new, _ = h.advance_trace(nxt,t,source=stimulus,observed=~mask,
                                    retention=rng.random(8), injection=rng.random(8))
            limit = np.maximum(np.linalg.norm(nxt.coordinates,axis=-1),
                               np.linalg.norm(stimulus,axis=-1))
            self.assertTrue(np.all(np.linalg.norm(new.coordinates,axis=-1) <= limit + 1e-14))
            nxt = new

    def test_invalid_inputs(self):
        for v in (self.bins.astype(float), self.bins.copy() - 256, np.zeros((8, 5), int),
                  np.zeros((1, 7, 5), int), self.bins + 256):
            with self.assertRaises(ValueError):
                h.encode(v)
        x = h.encode(self.bins)
        for shifts in ([0]*7, [0.0]*8, [False]*8):
            with self.assertRaises(ValueError):
                h.rotate(x, shifts)
        z = x.copy()
        z[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            h.rotate(z, self.shifts)
        with self.assertRaises(ValueError):
            h.overlap_bounds(x*100, x)
        with self.assertRaises(ValueError):
            h.overlap_bounds(x.astype(np.float32), x)
        # Normalize before adding to prevent signed integer overflow.
        maximum = np.full(8, np.iinfo(np.int64).max)
        np.testing.assert_array_equal(h.shift_bins(self.bins, maximum),
                                      h.shift_bins(self.bins, maximum % 256))

    def test_bridge_contract_without_torch(self):
        class Source:
            n_modules, bins_per_module, active_per_module, d_out = 8, 256, 5, 64
            def __init__(self, rows): self.rows = rows
            def _token_bins(self, i): return self.rows[i]
        source = Source(self.bins.copy())
        before = source.rows.copy()
        table = h.compile_native_tokens(source, [2, 0, 2])
        self.assertEqual(table.token_ids, (2, 0, 2))
        self.assertEqual(table.geometry, h.GEOMETRY_ID)
        np.testing.assert_array_equal(table.bins, np.sort(before[[2, 0, 2]], axis=-1))
        np.testing.assert_array_equal(table.flat, h.encode(before[[2, 0, 2]], dtype=np.float32).reshape(3, 64))
        np.testing.assert_array_equal(source.rows, before)
        self.assertFalse(table.bins.flags.writeable)
        self.assertFalse(table.coordinates.flags.writeable)
        self.assertEqual(h.compile_native_tokens(source, []).flat.shape, (0, 64))
        with self.assertRaises(ValueError):
            h.compile_native_tokens(source, [True])
        source.d_out = 32
        with self.assertRaises(ValueError):
            h.compile_native_tokens(source, [0])

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch not installed")
    def test_actual_native_encoder_capture(self):
        import torch
        from ziwago.core.sdr import CompositionalVSABPEEncoder
        with tempfile.TemporaryDirectory() as root:
            vocab, merges = Path(root)/"vocab.json", Path(root)/"merges.txt"
            vocab.write_text(json.dumps({"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4}))
            merges.write_text("#version: 0.2\na b\nab c\n")
            enc = CompositionalVSABPEEncoder(str(vocab), str(merges), n_base=3, seed=19)
            ids = [0, 1, 2, 3, 4, 9]
            rng = torch.random.get_rng_state().clone()
            weights, base = enc.w_proj.clone(), enc.base_active_bins.clone()
            hashed_before = enc.hashed_sdr.export_state_dict()
            legacy = enc.compile_cortical_table(ids).clone()
            table = enc.compile_harmonic_microzones(ids)
            expected = np.stack([np.sort(enc._token_bins(i).detach().cpu().numpy(), axis=-1) for i in ids])
            np.testing.assert_array_equal(table.bins, expected)
            self.assertTrue(torch.equal(legacy, enc.compile_cortical_table(ids)))
            self.assertTrue(torch.equal(weights, enc.w_proj))
            self.assertTrue(torch.equal(base, enc.base_active_bins))
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            hashed_after = enc.hashed_sdr.export_state_dict()
            self.assertTrue(torch.equal(hashed_before["micro_weights"], hashed_after["micro_weights"]))
            self.assertEqual(hashed_before["learn_updates"], hashed_after["learn_updates"])


if __name__ == "__main__":
    unittest.main()
