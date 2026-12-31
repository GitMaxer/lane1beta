"""Opt-in native CPU checks. Requires pinned HKB sources, see README."""

import unittest
from dataclasses import replace

import numpy as np
import torch

from ...hkb.body import KnowledgeBody
from ...hkb.bound_world import HOME, ROLES, record, report
from ...hkb.superposition import Memory
from .bridge import FrozenProjection, ReadMap, chart
from .hkb_probe import POLES, check_source
from .packet import Packet, pack, read_packet
from .weights_probe import PARENTS, SLOTS, WIDTH, compress, match, route, write


class Routing(unittest.TestCase):
    def setUp(self):
        self.keys = np.zeros((PARENTS, SLOTS, PARENTS))
        self.keys[0] = np.eye(PARENTS)[2:6]
        self.keys[1] = np.eye(PARENTS)[6:10]
        self.q = np.zeros((1, PARENTS))
        self.q[0, :2] = 1.0, 0.8

    def test_single_pair_and_out_of_scope(self):
        self.assertEqual(pack(self.q, self.keys), Packet(bytes([0]), b""))
        self.q[0, 6] = 0.3
        self.assertEqual(pack(self.q, self.keys), Packet(bytes([1]), bytes([4])))
        self.q[0, 2] = 0.3
        self.assertFalse(route(self.q, self.keys).any())
        self.assertEqual(set(pack(self.q, self.keys).slots), {0, 4})
        self.q[0, 6] = 0.1
        self.assertEqual(pack(self.q, self.keys).counts, bytes([1]))
        frozen = self.keys.copy()
        p = pack(self.q, self.keys, policy="relative")
        self.assertEqual(p.slots, bytes([0, 4]))
        self.assertEqual(p.nbytes, 3)
        np.testing.assert_array_equal(self.keys, frozen)

    def test_invalid_packet(self):
        for counts, slots in (
            ([1], []),
            ([2], [1, 1]),
            ([2], [1, 2]),
            ([3], [0, 4, 8]),
            ([], []),
        ):
            with self.assertRaises(ValueError):
                Packet(bytes(counts), bytes(slots))
        self.q[0, -1] = np.nan
        with self.assertRaises(ValueError):
            pack(self.q, self.keys)

    def test_support_and_adaptive_columns(self):
        with self.assertRaises(ValueError):
            write(np.array([0]), np.ones((1, WIDTH)), 1)
        w = np.eye(WIDTH)
        w[:, :4] = w[:, 0:1]
        z = np.eye(WIDTH)
        x, compact = compress(z, w, w[:, ::4])
        self.assertEqual(compact.shape, (WIDTH, WIDTH - 3))
        np.testing.assert_array_equal(x @ compact.T, z @ w.T)

    def test_silence_and_tie(self):
        pred = match(np.array([[0, 0], [1, 1], [0, 1]]), np.eye(2))
        np.testing.assert_array_equal(pred, [-1, -1, 1])


class BoundRead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        check_source()
        cls.roles = chart(45)
        cls.sensory = np.eye(WIDTH, dtype=np.float32)[:4].copy()
        cls.sensory[3] = (cls.sensory[0] + cls.sensory[2]) / 2
        cls.proj = FrozenProjection(cls.roles, cls.sensory)

    def setUp(self):
        names = [f"s{i}" for i in range(PARENTS)]
        self.keys = [(*HOME, "sense", "agent", who, "patient") for who in names]
        self.facets = np.tile(np.arange(SLOTS), (PARENTS, 1))
        self.body = KnowledgeBody("tests", [*names, "sensor"], {"sense": ROLES})
        for i in range(2):
            record(
                self.body,
                names[i],
                names[i],
                {0: POLES[0], 1: POLES[0], 2: POLES[i], 3: POLES[3]},
            )
        self.mem = Memory.acquire(self.body, ("sense",), width=256)
        self.map = ReadMap(self.mem, self.keys, self.facets, self.roles)

    def test_matches_dense_and_signed_projection(self):
        z = np.eye(WIDTH)[:8]
        frame = self.map.read(z)
        separated = self.map.separate(np.arange(8, dtype=np.uint8))
        self.assertFalse(frame.execution_permitted)
        self.assertFalse(frame.signal.flags.writeable)
        np.testing.assert_allclose(frame.signal, separated.signal)
        np.testing.assert_allclose(
            self.proj.current(frame.signal).numpy(),
            self.sensory[[0, 0, 0, 3, 0, 0, 1, 3]],
            atol=2e-6,  # Two signed float32 accumulations over 256 inputs.
        )
        a, b = self.proj.synapses
        self.assertTrue((a.w >= 0).all() and (b.w <= 0).all())
        self.assertFalse(a.learning_enabled or b.learning_enabled)

    def test_typed_agreement_is_required(self):
        packet = Packet(bytes([2, 2, 2, 2, 1, 0]), bytes([0, 4, 0, 5, 2, 6, 0, 8, 7]))
        result = read_packet(packet, self.map, self.proj)
        # Second pair has equal currents but two different facet IDs.
        self.assertEqual(
            (torch.linalg.vector_norm(result, dim=1) > 0).tolist(),
            [True, False, False, False, True, False],
        )

    def test_missing_support_cannot_be_renormalized(self):
        z = np.zeros((2, WIDTH))
        z[0, [0, 8]] = 0.5
        frame = self.map.read(z)
        self.assertEqual(frame.status, ("unsupported", "unknown"))
        self.assertFalse(frame.signal.any())

    def test_conflict_and_stale_plan(self):
        q = np.eye(WIDTH)[:2]
        self.body.write(
            report("s0", "red", "s0", {0: POLES[2], 1: POLES[0]}, 1), expected_prior=0
        )
        self.assertEqual(self.map.read(q).status, ("stale", "stale"))
        self.assertFalse(
            read_packet(Packet(bytes([2]), bytes([0, 4])), self.map, self.proj).any()
        )
        now = ReadMap(self.mem.refresh(), self.keys, self.facets, self.roles)
        frame = now.read(q)
        self.assertEqual(frame.status, ("unsupported", "supported"))
        self.assertFalse(frame.signal[0].any())
        self.assertTrue(frame.signal[1].any())

    def test_corrupt_content_and_invalid_axes(self):
        page = self.mem.pages[0]
        damaged = replace(
            self.mem, pages=(replace(page, signal=bytes(len(page.signal))),)
        )
        with self.assertRaises(ValueError):
            ReadMap(damaged, self.keys, self.facets, self.roles)
        with self.assertRaises(ValueError):
            ReadMap(self.mem, self.keys, self.facets, np.zeros_like(self.roles))
        with self.assertRaises(ValueError):
            ReadMap(self.mem, self.keys, np.zeros_like(self.facets), self.roles)

    def test_query_shape_and_scope(self):
        for indices, value in (([0, 4, 8], 1 / 3), ([1], 2), ([2], np.nan), ([3], -1)):
            z = np.zeros((1, WIDTH))
            z[0, indices] = value
            with self.assertRaises(ValueError):
                self.map.read(z)
        with self.assertRaises(ValueError):
            self.map.separate(np.array([256]))
        with self.assertRaises(ValueError):
            self.map.read(np.ones((1, 64)))
