"""Read-only, in-memory conformance tests for the detached CPU restore probe.

The stand-in stream exercises exact stock helper control flow but is not a disk
benchmark. Real temporary disk and native transaction tests are in native_probe.
"""
from __future__ import annotations

import hashlib
import io
import unittest
from unittest.mock import patch

import torch
from ziwago.organism import flat
import bounded_readinto as candidate


def tensor_bytes(t):
    return t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def image_for(tensor, *, prefix=b"prefix", suffix=b"suffix"):
    """Build fixture from actual stock logical chunk iterator."""
    raw_chunks = [tensor_bytes(chunk) for _, chunk in flat._runtime_tensor_chunks(tensor)]
    return prefix + b"".join(raw_chunks) + suffix, {
        "offset": len(prefix),
        "shape": tuple(tensor.shape),
        "dtype": tensor.dtype,
        "chunk_sha256": tuple(hashlib.sha256(raw).digest() for raw in raw_chunks),
    }


class ReadSpy(io.BytesIO):
    def __init__(self, value, *, mutate_on_rewind=None, short_readinto=False):
        super().__init__(value)
        self.seeks = 0
        self.read_calls = []
        self.readinto_calls = []
        self.buffer_ids = []
        self.mutate_on_rewind = mutate_on_rewind
        self.short_readinto = short_readinto

    def seek(self, pos, whence=0):
        self.seeks += 1
        if self.seeks == 2 and self.mutate_on_rewind is not None:
            super().seek(self.mutate_on_rewind)
            value = super().read(1)
            super().seek(self.mutate_on_rewind)
            super().write(bytes([value[0] ^ 1]))
        return super().seek(pos, whence)

    def read(self, n=-1):
        self.read_calls.append(n)
        return super().read(n)

    def readinto(self, view):
        self.readinto_calls.append(len(view))
        self.buffer_ids.append(id(view.obj))
        if self.short_readinto:
            return super().readinto(view[:-1])
        return super().readinto(view)


class ImagePath:
    def __init__(self, value, **kw):
        self.stream = ReadSpy(value, **kw)
        self.open_calls = 0

    def open(self, mode):
        assert mode == "rb"
        self.open_calls += 1
        return self.stream


class TestReadinto(unittest.TestCase):
    def setUp(self):
        self.cap = patch.object(flat, "_EVALUATION_BACKUP_CHUNK_BYTES", 64)
        self.cap.start()

    def tearDown(self):
        self.cap.stop()

    def assertExact(self, left, right):
        self.assertEqual(left.shape, right.shape)
        self.assertEqual(left.dtype, right.dtype)
        self.assertEqual(tensor_bytes(left), tensor_bytes(right))

    def assertPairedRestore(self, before, **kwargs):
        raw, meta = image_for(before, **kwargs)
        stock = before.clone(memory_format=torch.preserve_format)
        alt = before.clone(memory_format=torch.preserve_format)
        stock.zero_()
        alt.zero_()
        st_ver, alt_ver = stock._version, alt._version
        expected_chunks = [x.numel() * before.element_size() for _, x in flat._runtime_tensor_chunks(before)]
        stock_path, alt_path = ImagePath(raw), ImagePath(raw)
        flat._restore_runtime_tensor_backup(stock, stock_path, meta)
        candidate.restore_readinto(alt, alt_path, meta)
        self.assertExact(stock, before)
        self.assertExact(alt, before)
        self.assertEqual(stock._version - st_ver, alt._version - alt_ver)
        self.assertEqual(alt._version - alt_ver, len(expected_chunks))
        self.assertEqual(stock_path.stream.read_calls, expected_chunks * 2)
        self.assertEqual(alt_path.stream.readinto_calls, expected_chunks * 2)
        self.assertEqual(len(set(alt_path.stream.buffer_ids)), 1)
        self.assertEqual((stock_path.stream.seeks, alt_path.stream.seeks), (2, 2))
        self.assertEqual((stock_path.open_calls, alt_path.open_calls), (1, 1))

    def test_fp32_multiple_chunks_short_final(self):
        self.assertPairedRestore(torch.arange(65, dtype=torch.float32))

    def test_transposed_tensor(self):
        self.assertPairedRestore(torch.arange(64, dtype=torch.float32).reshape(8, 8).t())

    def test_expanded_alias_copy_failure_matches_stock(self):
        before = torch.tensor([1.], dtype=torch.float32).expand(32)
        raw, meta = image_for(before)
        for fn in (flat._restore_runtime_tensor_backup, candidate.restore_readinto):
            base = torch.zeros(1)
            target = base.expand(32)
            v = target._version
            with self.assertRaisesRegex(RuntimeError, "more than one element"):
                fn(target, ImagePath(raw), meta)
            self.assertEqual(target._version, v)
            self.assertEqual(float(base), 0.)

    def test_signed_zero_nan_payload(self):
        a = torch.tensor([-2147483648, 0x7FC05678, 0x7F800000, -8388608], dtype=torch.int32)
        self.assertPairedRestore(a.view(torch.float32).repeat(17))

    def test_scalar_and_int64(self):
        self.assertPairedRestore(torch.tensor(-3., dtype=torch.float64))
        self.assertPairedRestore(torch.arange(33, dtype=torch.int64))

    def test_noncontiguous_oversized_row_falls_back(self):
        before = torch.arange(64, dtype=torch.float32).reshape(8, 8).t()
        with patch.object(flat, "_EVALUATION_BACKUP_CHUNK_BYTES", 16):
            raw, meta = image_for(before)
            self.assertIsNone(candidate.buffer_capacity(before))
            target = torch.zeros_like(before, memory_format=torch.preserve_format)
            with patch.object(candidate, "_STOCK_RESTORE", wraps=flat._restore_runtime_tensor_backup) as stock:
                candidate.restore_readinto(target, ImagePath(raw), meta)
                stock.assert_called_once()
            self.assertExact(target, before)

    def test_capacity_fallback_empty_and_subclass_unusual(self):
        self.assertIsNone(candidate.buffer_capacity(torch.empty(0)))
        self.assertIsNone(candidate.buffer_capacity(torch.empty(4, device="meta")))
        self.assertIsNone(candidate.buffer_capacity(torch.nn.Parameter(torch.ones(4))))

    def _both_fail_without_write(self, raw, meta, before, match):
        for fn in (flat._restore_runtime_tensor_backup, candidate.restore_readinto):
            target = before.clone(memory_format=torch.preserve_format).fill_(-1)
            initial = tensor_bytes(target)
            version = target._version
            with self.assertRaisesRegex(RuntimeError, match):
                fn(target, ImagePath(raw), meta)
            self.assertEqual(tensor_bytes(target), initial)
            self.assertEqual(target._version, version)

    def test_late_chunk_damage_first_pass(self):
        before = torch.arange(64, dtype=torch.float32).reshape(8, 8).t()
        raw, meta = image_for(before, suffix=b"")
        bad = bytearray(raw)
        bad[-1] ^= 1
        self._both_fail_without_write(bad, meta, before, "before-image digest mismatch")

    def test_truncated_late_chunk(self):
        before = torch.arange(65, dtype=torch.float32)
        raw, meta = image_for(before, suffix=b"")
        self._both_fail_without_write(raw[:-1], meta, before, "truncated disk backup")

    def test_missing_and_excess_digest(self):
        before = torch.arange(65, dtype=torch.float32)
        raw, meta = image_for(before)
        self._both_fail_without_write(raw, {**meta, "chunk_sha256": None}, before,
                                      "missing disk backup")
        self._both_fail_without_write(raw, {**meta, "chunk_sha256": ()}, before,
                                      "before-image digest mismatch")
        self._both_fail_without_write(raw, {**meta, "chunk_sha256": meta["chunk_sha256"] + (b"x",)},
                                      before, "before-image chunk count mismatch")

    def test_wrong_shape_and_dtype(self):
        before = torch.arange(16, dtype=torch.float32)
        raw, meta = image_for(before)
        self._both_fail_without_write(raw, {**meta, "shape": (4, 4)}, before, "changed shape or dtype")
        self._both_fail_without_write(raw, {**meta, "dtype": torch.int32}, before, "changed shape or dtype")

    def test_second_pass_mutation_rechecked_before_copy(self):
        before = torch.arange(48, dtype=torch.float32)
        raw, meta = image_for(before)
        outcomes = []
        for fn in (flat._restore_runtime_tensor_backup, candidate.restore_readinto):
            target = before.clone().fill_(-5)
            v = target._version
            # First chunk has been repaired before the second chunk's
            # failed second-pass authentication. This is stock behavior.
            with self.assertRaisesRegex(RuntimeError, "before-image digest mismatch"):
                fn(target, ImagePath(raw, mutate_on_rewind=meta["offset"] + 64), meta)
            self.assertExact(target[:16], before[:16])
            self.assertEqual(target._version - v, 1)
            self.assertTrue(torch.all(target[16:] == -5))
            outcomes.append(tensor_bytes(target))
        self.assertEqual(*outcomes)

    def test_short_readinto_refusal_no_stale_bytes(self):
        before = torch.arange(65, dtype=torch.float32)
        raw, meta = image_for(before)
        target = torch.zeros_like(before)
        v = target._version
        with self.assertRaisesRegex(RuntimeError, "truncated disk backup"):
            candidate.restore_readinto(target, ImagePath(raw, short_readinto=True), meta)
        self.assertEqual(target._version, v)

    def test_post_copy_readback_failure_not_suppressed(self):
        before = torch.arange(16, dtype=torch.float32)
        raw, meta = image_for(before)
        for fn in (flat._restore_runtime_tensor_backup, candidate.restore_readinto):
            target = torch.zeros_like(before)
            with patch.object(flat, "_runtime_tensor_bytes_equal", return_value=False) as readback:
                with self.assertRaisesRegex(RuntimeError, "rollback verification failed"):
                    fn(target, ImagePath(raw), meta)
                readback.assert_called_once()


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
