"""Detached h/g geometry, role algebra and TensorSketch operator contracts."""
import unittest
import numpy as np

from ziwago.core import harmonic_microzones as hmt
from experiments.knowledge_core_unification.decoupled_hdc_zap.geometry import (
    Layout, Knowledge, GeometryComposer, TensorSketch, PAIRS,
)


class GeometryContractTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.bins = np.argsort(self.rng.random((3, 8, 256)), axis=-1)[..., :5]
        self.coords = hmt.encode(self.bins)
        self.layout = Layout()
        self.h = Knowledge.from_hmt(*self.coords, dtype=np.float64)

    def test_exact_width_and_fields_are_immutable_owned_values(self):
        source = self.rng.normal(size=64).astype(np.float32)
        k = Knowledge.from_vector(source)
        original = k.vector.tobytes()
        ident = k.identity
        source[:] = 0
        self.assertEqual(k.nbytes, 256)
        self.assertEqual(k.vector.tobytes(), original)
        self.assertEqual(k.identity, ident)
        for f, w in zip(k.fields, (24, 24, 16)):
            self.assertEqual(f.shape, (w,))
            with self.assertRaises(ValueError):
                f.setflags(write=True)
            with self.assertRaises(ValueError):
                f[0] = 0
        with self.assertRaises(ValueError):
            k.vector.setflags(write=True)
        self.assertEqual(k, Knowledge.from_vector(k.vector))
        self.assertNotEqual(k.identity, Knowledge.from_vector(k.vector, Layout((20, 20, 24))).identity)

    def test_layout_native_equivariance_and_locality(self):
        shifts = np.array([3, -17, 0, 5, 65, 255, 258, -256])
        for widths in ((24, 24, 16), (20, 20, 24), (16, 16, 32), (32, 16, 16), (22, 22, 20)):
            layout = Layout(widths)
            k = Knowledge.from_hmt(*self.coords, layout=layout, dtype=np.float64)
            for i in range(3):
                moved = k.rotate(i, shifts)
                expected = hmt.encode(hmt.shift_bins(self.bins[i], shifts))
                np.testing.assert_allclose(moved.field(i), layout.select_hmt(expected, i), atol=7e-16, rtol=0)
                np.testing.assert_allclose(moved.unrotate(i, shifts).field(i), k.field(i), atol=3e-16, rtol=0)
                np.testing.assert_allclose(np.linalg.norm(moved.field(i)), np.linalg.norm(k.field(i)), atol=3e-16)
                for j in range(3):
                    if j != i:
                        self.assertEqual(moved.field(j).tobytes(), k.field(j).tobytes())
                self.assertEqual(k.rotate(i, 256).identity, k.identity)
        for bad in ((24, 24, 15), (3, 27, 34), (64, 0, 0), (False, 32, 32)):
            with self.assertRaises(ValueError):
                Layout(bad)

    def test_vsa_binding_is_exact_inverse_and_block_local(self):
        k = Knowledge.from_hmt(*self.coords)
        p = self.rng.permutation(k.layout.widths[1]//2)
        b = k.bind("relation", p)
        self.assertNotEqual(k.identity, b.identity)
        self.assertEqual(b.unbind("relation", p), k)
        self.assertEqual(b.field("context").tobytes(), k.field("context").tobytes())
        self.assertEqual(b.field("object").tobytes(), k.field("object").tobytes())
        f64 = np.ones(k.layout.widths[1], dtype=np.float64)
        changed = k.with_field(1, f64)
        self.assertEqual(changed.field(0).tobytes(), k.field(0).tobytes())
        self.assertEqual(changed.field(2).tobytes(), k.field(2).tobytes())
        with self.assertRaises(ValueError):
            k.bind("context", (0,) * 8)

    def test_fft_matches_explicit_hashed_outer(self):
        for size in (1, 7, 64, 85, 256, 512):
            plan = TensorSketch((24, 16), size, 123)
            a = self.rng.normal(size=(8, 24))
            b = self.rng.normal(size=(8, 16))
            raw = plan(a, b)
            expected = np.zeros_like(raw)
            for i in range(24):
                for j in range(16):
                    bucket = (plan.hashes[0][i]+plan.hashes[1][j]) % size
                    expected[:, bucket] += plan.signs[0][i]*plan.signs[1][j]*a[:, i]*b[:, j]
            np.testing.assert_allclose(raw, expected, atol=1e-12, rtol=1e-12)
            same = TensorSketch((24, 16), size, 123)
            np.testing.assert_array_equal(raw, same(a, b))
            self.assertEqual(plan.parameter_nbytes, (24+16)*5)
            for t in plan.hashes+plan.signs:
                self.assertFalse(t.flags.writeable)
        p = TensorSketch((20, 20), 128, 77)
        a, b = self.rng.normal(size=(2, 20))
        self.assertFalse(np.allclose(p(a, b), p(b, a)))
        with self.assertRaises(ValueError):
            p(np.ones((2, 20)), np.ones((3, 20)))

    def test_sparse_composition_executes_only_active_pairs(self):
        h = self.h
        for width in (256, 512):
            for direct in (0, width//2, width):
                composer = GeometryComposer(h.layout, width, direct, seed=10)
                all_active = composer.compose(h)
                q = composer.compose(h, weights=(.7, .2, .8), active=(True, False, True))
                q_names = composer.compose(h, weights=(.7, .2, .8), active=("object", "context"))
                self.assertEqual(q.vector.tobytes(), q_names.vector.tobytes())
                self.assertEqual(q.active_fields, (0, 2))
                self.assertEqual(q.active_pairs, ((0, 2),) if direct != width else ())
                self.assertEqual(q.fft_forward_calls, 2 if direct != width else 0)
                self.assertEqual(q.fft_inverse_calls, 1 if direct != width else 0)
                self.assertEqual(q.weights, (.7, 0, .8))
                self.assertEqual(q.vector.nbytes, width*4)
                self.assertEqual(all_active.active_coordinates, width)
                self.assertLess(q.active_coordinates, width)
                np.testing.assert_array_equal(q.vector[q.direct_slices[1]], 0)
                for i, pair in enumerate(PAIRS):
                    if 1 in pair:
                        np.testing.assert_array_equal(q.vector[q.pair_slices[i]], 0)
                # Inactive knowledge can be completely different, yet the
                # computed content and active work remain identical.
                changed = h.with_field(1, self.rng.normal(size=24))
                self.assertNotEqual(changed.identity, h.identity)
                self.assertEqual(composer.compose(changed, q.weights).vector.tobytes(), q.vector.tobytes())
                self.assertEqual(h.identity, self.h.identity)
                self.assertEqual(composer.compose(h, weights=(0, 0, 0)).vector.tobytes(), np.zeros(width, np.float32).tobytes())
                zero = Knowledge.from_vector(np.zeros(64))
                self.assertEqual(composer.compose(zero).vector.tobytes(), np.zeros(width, np.float32).tobytes())
                with self.assertRaises(ValueError):
                    composer.compose(h, weights=(1, 0, -0.5))
                with self.assertRaises(ValueError):
                    composer.compose(h, active=(0, 0))
                with self.assertRaises(ValueError):
                    composer.compose(Knowledge.from_vector(h.vector, Layout((20,20,24))))

    def test_no_inactive_field_loading_and_batched_composition(self):
        composer = GeometryComposer(self.layout, 256, 128, 10)
        fields = tuple(np.stack([a, a*0.5, a]) for a in self.h.fields)
        batch = composer.compose_many(fields, active=(0, 2))
        self.assertEqual(batch.vector.shape, (3, 256))
        for i in range(3):
            k = Knowledge(self.layout, tuple(f[i] for f in fields))
            np.testing.assert_allclose(batch.vector[i], composer.compose(k, active=(0, 2)).vector, atol=1e-6)
        invalid_inactive = (fields[0], np.full_like(fields[1], np.nan), fields[2])
        # Batch shape validation does not inspect inactive contents. Live
        # Knowledge has already validated all its immutable fields at creation.
        np.testing.assert_array_equal(batch.vector, composer.compose_many(invalid_inactive, active=(0,2)).vector)
        with self.assertRaises(ValueError):
            composer.compose_many(invalid_inactive)


if __name__ == "__main__":
    unittest.main()
