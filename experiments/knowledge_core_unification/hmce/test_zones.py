"""Microfield compatibility, geometric and source isolation contracts."""

import json
import unittest
from dataclasses import replace

import numpy as np

from experiments.knowledge_core_unification.hmce import EvolvingGraph, Profile
from experiments.knowledge_core_unification.hmce.router import (
    current_field,
    hkb_query,
    live_read,
    specialize,
)
from experiments.knowledge_core_unification.hmce.zone_probe import (
    _law_panel,
    _panel,
    _world,
)
from experiments.knowledge_core_unification.hmce.zones import (
    MODES,
    NEXT,
    QUANTA,
    ZoneBank,
    Zones,
    _pack,
    _table,
)
from experiments.knowledge_core_unification.microfield import Microfield
from experiments.knowledge_core_unification.microfield.test_microfield import fixture


def _zones(x):
    return Zones.from_field(Microfield.from_profile(Profile({"hub": x})))


def _bank(a, b, mode):
    return ZoneBank(
        (("a", "a0", a), ("a", "a1", a), ("b", "b0", b), ("b", "b1", b)), mode
    )


class ZoneTests(unittest.TestCase):
    def test_microfield_inverse_and_unknown(self):
        src = Microfield.from_weights(
            {"hub": (0.2, 0.3, 0.5), "metaphor": (1 / 3, 1 / 3, 1 / 3)}
        )
        z = Zones.from_field(src)
        np.testing.assert_array_equal(src.known, z.microfield().known)
        np.testing.assert_allclose(src.points, z.microfield().points, atol=1e-14)
        self.assertFalse(z.paired.any())
        self.assertIsNone(z.microfield().weights("agent"))
        self.assertIsNotNone(z.microfield().weights("metaphor"))
        with self.assertRaises(ValueError):
            z.local.setflags(write=True)

    def test_unknown_neutral_and_balanced_opposites(self):
        neutral = _zones(0.5)
        balanced = Zones.from_field(Microfield.from_weights({"hub": (0.5, 0, 0.5)}))
        zero = np.zeros(64)
        self.assertEqual(
            _bank(neutral, balanced, "scalar").read(balanced, zero).status, "ambiguous"
        )
        missing = Zones.from_field(Microfield.from_profile(Profile()))
        for mode in MODES[1:]:
            b = _bank(neutral, balanced, mode)
            self.assertEqual(b.read(missing, zero).status, "unknown")
            self.assertEqual(b.read(neutral, zero).winner, "a")
            self.assertEqual(b.read(balanced, zero).winner, "b")

    def test_packed_codes_roundtrip_and_reserved_unknown(self):
        for k, q in QUANTA.items():
            table = _table(k)
            self.assertLessEqual(len(table), 255)
            self.assertEqual(table.dtype, np.uint8)
            np.testing.assert_array_equal(_pack(table / q, k), np.arange(len(table)))
            self.assertEqual(_pack(np.zeros((1, k)), k)[0], 255)

    def test_input_rejection(self):
        mask = np.zeros((1, 64), bool)
        for val in (1, 1e200, np.nan, -1):
            with self.assertRaises(ValueError):
                Zones.observe(np.full(mask.shape, val), mask)
        z = _zones(1)
        with self.assertRaises(ValueError):
            Zones(z.local, np.ones((64, 4)), z.paired)
        with self.assertRaises(ValueError):
            ZoneBank((("a", "g", z), ("b", "g", z)))
        with self.assertRaises(ValueError):
            _bank(z, z, "adaptive").read(z, np.full(64, np.nan))
        with self.assertRaises(ValueError):
            _bank(z, z, "scaled").read(z, np.zeros(64), min_coverage=0)

    def test_covariance_uses_only_simultaneous_ticks(self):
        x = np.zeros((4, 64))
        x[:, :2] = [[-1, 1], [1, -1], [1, 0], [0, 1]]
        m = x != 0
        z = Zones.observe(x, m)
        self.assertTrue(z.repeated[0])
        np.testing.assert_allclose(z.covariance[0], [-0.75, 0, 0, 0], atol=1e-14)
        self.assertEqual(z.repeated.sum(), 1)
        single = Zones.observe(x[1:], m[1:])
        self.assertTrue(single.paired[0])
        self.assertFalse(single.repeated.any())
        self.assertFalse(single.covariance.any())
        with self.assertRaises(ValueError):
            replace(single, covariance=z.covariance)
        with self.assertRaises(ValueError):
            z.covariance.setflags(write=True)

    def test_learned_projection_tracks_magnitude_and_transfers(self):
        def joint(amplitude, aligned):
            x = np.zeros((8, 64))
            x[:, 0] = amplitude * np.array([1, 0, -1, 0] * 2)
            x[:, 1] = amplitude * np.roll([1, 0, 1, 0, -1, 0, -1, 0], int(not aligned))
            return Zones.observe(x, np.ones_like(x, bool))

        a, b = joint(0.6, True), joint(0.6, False)
        bank = _bank(a, b, "covariant")
        self.assertEqual(bank.projection.tolist(), [3])
        self.assertEqual(bank.storage["payload"], 2 * 65)
        self.assertEqual(bank.width, 257)
        for label, same in [("a", True), ("b", False)]:
            q = joint(0.3, same)
            self.assertEqual(bank.read(q, np.zeros(64)).winner, label)
            self.assertIsNone(
                bank.read(Zones.from_field(q.microfield()), np.zeros(64)).winner
            )

    def test_support_threshold_on_every_slot(self):
        a, b = _zones(1), _zones(0)
        model = ZoneBank((("a", "p", a), ("b", "q", b)))
        self.assertFalse(model.expand()[1].any())
        self.assertEqual(model.read(a, np.zeros(64)).status, "unknown")
        self.assertTrue(all(i // 8 == j // 8 for i, j in enumerate(NEXT)))

    def test_trained_layout_and_payload(self):
        fit, held = _panel(8501, "mixed")
        for mode in MODES:
            b = ZoneBank(fit, mode)
            values, mask = b.expand()
            self.assertEqual(values.shape, (16, b.width))
            self.assertTrue(mask.all())
            self.assertTrue(np.isfinite(values).all())
            self.assertFalse(values.flags.writeable)
            if mode in ("adaptive", "scaled", "compact", "projected", "covariant"):
                self.assertGreater(b.width, 256)
                self.assertLess(b.width, 512)
                self.assertEqual(b.read(held[0][1], held[0][2]).winner, held[0][0])
        a, b = ZoneBank(fit, "adaptive"), ZoneBank(fit, "scaled")
        self.assertLess(b.storage["payload"], a.storage["payload"])

    def test_batched_read_matches_single_with_masks_and_block_boundary(self):
        fit, held = _panel(8513, "mixed")
        missing = Zones.from_field(Microfield.from_profile(Profile()))
        rows = [held[i] for i in (0, 5, 6, 9)]
        for mode in MODES:
            b = ZoneBank(fit, mode)
            queries = tuple(x for _, x, _, _ in rows) + (missing,)
            cues = np.vstack([v for _, _, v, _ in rows] + [np.zeros(64)])
            many = b.read_many(queries, cues)
            for x, cue, batched in zip(queries, cues, many, strict=True):
                single = b.read(x, cue)
                self.assertEqual(single.status, batched.status)
                self.assertEqual(single.ranking, batched.ranking)
                np.testing.assert_array_equal(single.evidence, batched.evidence)
        self.assertEqual(
            b.read_many(queries * 26, np.tile(cues, (26, 1)))[-1].status, "unknown"
        )
        with self.assertRaises(ValueError):
            b.read_many(queries, cues[:-1])
        with self.assertRaises(ValueError):
            b.read_many(queries, cues * np.nan)

    def test_signed_cue_is_salience_only(self):
        train, held = _panel(8513, "pair")
        bank = ZoneBank(train, "regional")
        label, z, x, _ = held[0]
        self.assertEqual(bank.read(z, x).ranking, bank.read(z, -x).ranking)
        self.assertEqual(bank.read(z, x).winner, label)
        self.assertIsNone(ZoneBank(train, "five").read(z, x).winner)
        self.assertFalse(bank.read(z, x).execution_permitted)

    def test_live_wrong_shortlist_and_retraction(self):
        _, cues, owner, atlas, target, _, bridge, record, _ = fixture(8387)
        pin = record(target, "s1", 0, cats=[("hub", True)])
        record(target, "s2", 0, cats=[("hub", True)])
        q = _zones(0.5)
        bank = _bank(q, _zones(1), "triangle")
        args = (bridge, "s", cues, "object")

        def read():
            return live_read(bank, q, np.zeros(64), *args, categories=("topology",))

        result = read()
        self.assertEqual(result.navigation.winner, "a")
        self.assertEqual(result.frame.identity, "target")
        self.assertFalse(result.frame.checked_shortlist_hit)
        self.assertFalse(result.execution_permitted)

        def now(r):
            return current_field(bridge, r, *args[1:], categories=("topology",))

        self.assertEqual(now(result).known.sum(), 1)
        atlas.revoke(owner, pin)
        self.assertIsNone(now(result))
        self.assertFalse(now(read()).known.any())
        self.assertIsNone(
            now(replace(result, frame=replace(result.frame, identity="a")))
        )

    def test_hkb_wire_keeps_known_zero_and_omits_unknown(self):
        def wire(q, when=1):
            return hkb_query(
                q,
                np.zeros(64),
                scope="test",
                context="local",
                time=when,
                provenance="p",
                uncertain=True,
                orientations=(("give", "agent", "alice", "patient", 0.8),),
            )

        packet = json.loads(wire(_zones(0.5)))
        self.assertEqual(packet["version"], "hkb.query.v1")
        self.assertEqual(packet["micro"], {"hub": [0, 1, 0]})
        self.assertNotIn("target", packet)
        with self.assertRaises(ValueError):
            wire(_zones(0), True)

    def test_semantic_split_requires_consistent_joint_witnesses(self):
        w = _world(8501)
        lab = EvolvingGraph(*w.batches).law_space(2)
        prior, f, p, fields, held = _law_panel(8501, w, lab)
        self.assertEqual(prior.evolve(f, p).status, "inseparable")
        weak = specialize(prior, f, p, fields, mode="nine")
        self.assertEqual(weak.status, "inseparable")
        decision = specialize(prior, f, p, fields, mode="scaled")
        self.assertEqual(decision.status, "split")
        self.assertIs(decision.rollback(), prior)
        for t, z in held:
            forecast = decision.predict(t.before, z)
            self.assertFalse(forecast.execution_permitted)
            self.assertLess(np.linalg.norm(t.after - forecast.vector), 0.05)
        # One identical 64D input, two different paired histories.
        t, z = held[0]
        self.assertGreater(
            np.linalg.norm(
                decision.predict(t.before, z).vector
                - decision.predict(t.before, held[-1][1]).vector
            ),
            0.1,
        )
        # v1 marginal transport alone cannot decide this paired exception.
        self.assertEqual(
            decision.predict(t.before, Zones.from_field(z.microfield())).status,
            "ambiguous_context",
        )
        unknown = Zones.from_field(Microfield.from_profile(Profile()))
        self.assertIsNone(decision.predict(t.before, unknown).vector)
        with self.assertRaises(ValueError):
            specialize(prior, f, p, {**fields, "leak": z})
