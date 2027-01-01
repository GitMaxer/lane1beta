"""Bounded transport contracts; no private checkpoint or native owner writes."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools.probes.frontier_checkpoint_transport import (
    CheckpointTransportError, load_verified_cpu_checkpoint, verified_checkpoint_stream,
)


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source.pt"
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.data = b"qualified source" * 100
        self.source.write_bytes(self.data)
        self.sha = hashlib.sha256(self.data).hexdigest()

    def stream(self, path=None, sha=None, cap=None):
        return verified_checkpoint_stream(self.source if path is None else path,
                                          self.sha if sha is None else sha,
                                          max_bytes=len(self.data) if cap is None else cap,
                                          snapshot_dir=self.scratch)

    def test_exact_bytes_and_descriptor_survive_path_replacement(self):
        replacement = self.root / "replacement.pt"
        replacement.write_bytes(b"untrusted bytes")
        with self.stream() as snapshot:
            # Windows may lock the open source; replacement must never be
            # required for the transport's ordinary correctness.
            if os.name != "nt":
                os.replace(replacement, self.source)
            self.assertEqual(snapshot.read(), self.data)
            snapshot.seek(0)
            self.assertEqual(hashlib.sha256(snapshot.read()).hexdigest(), self.sha)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_hash_refuses_before_yield(self):
        with self.assertRaisesRegex(CheckpointTransportError, "SHA-256 mismatch"):
            with self.stream(sha="0" * 64):
                self.fail("parser was reached")
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_invalid_budget_or_pin_never_opens_source(self):
        for kwargs in ({"cap": True}, {"cap": 0}, {"sha": "x" * 64}, {"sha": "abc"}):
            with mock.patch("os.open", side_effect=AssertionError("opened")):
                with self.assertRaises(CheckpointTransportError):
                    with self.stream(**kwargs):
                        self.fail("admitted")

    def test_exact_limit_and_too_small(self):
        with self.stream() as snapshot:
            self.assertEqual(snapshot.read(), self.data)
        with self.assertRaisesRegex(CheckpointTransportError, "size"):
            with self.stream(cap=len(self.data) - 1):
                self.fail("admitted")

    def test_regular_file_admission_and_empty(self):
        for path in (self.root, self.root / "missing"):
            with self.assertRaises(CheckpointTransportError):
                with self.stream(path=path):
                    self.fail("admitted")
        self.source.write_bytes(b"")
        with self.assertRaisesRegex(CheckpointTransportError, "empty"):
            with self.stream():
                self.fail("admitted")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "FIFO unavailable")
    def test_fifo_refused_without_blocking_open(self):
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(CheckpointTransportError, "regular file"):
            with self.stream(path=fifo):
                self.fail("admitted")

    def test_symbolic_link_refused(self):
        link = self.root / "link.pt"
        try:
            link.symlink_to(self.source)
        except (OSError, NotImplementedError):
            self.skipTest("symlink not available")
        with self.assertRaisesRegex(CheckpointTransportError, "regular file"):
            with self.stream(path=link):
                self.fail("admitted")

    def test_cleanup_if_consumer_raises(self):
        with self.assertRaisesRegex(RuntimeError, "consumer failure"):
            with self.stream() as stream:
                self.assertEqual(stream.read(4), self.data[:4])
                raise RuntimeError("consumer failure")
        self.assertTrue(stream.closed)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_concurrent_truncation_or_growth_refused_before_yield(self):
        # Force a different fstat between opening and finishing the snapshot.
        original = os.fstat
        for changed in (self.data[:-1], self.data + b"extra"):
            self.source.write_bytes(self.data)
            calls = 0

            def fstat(fd):
                nonlocal calls
                calls += 1
                if calls == 1:  # pre-copy descriptor identity
                    result = original(fd)
                    self.source.write_bytes(changed)
                    return result
                return original(fd)

            with mock.patch("os.fstat", side_effect=fstat):
                with self.assertRaises(CheckpointTransportError):
                    with self.stream():
                        self.fail("admitted changed source")
            self.assertEqual(list(self.scratch.iterdir()), [])

    def test_real_weights_only_parser_reads_snapshot_not_mutated_path(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch unavailable locally")
        torch.save({"value": torch.tensor([7])}, self.source)
        raw = self.source.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        original = torch.load

        def replaced(stream, **kwargs):
            self.assertTrue(hasattr(stream, "read"))
            self.assertEqual(kwargs, {"map_location": "cpu", "weights_only": True, "mmap": False})
            if os.name != "nt":
                torch.save({"value": torch.tensor([99])}, self.source)
            return original(stream, **kwargs)

        with mock.patch.object(torch, "load", side_effect=replaced):
            payload = load_verified_cpu_checkpoint(self.source, sha, max_bytes=len(raw),
                                                   snapshot_dir=self.scratch)
        self.assertEqual(payload["value"].tolist(), [7])
        self.assertEqual(list(self.scratch.iterdir()), [])
