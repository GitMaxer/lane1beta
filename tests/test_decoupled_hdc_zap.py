"""Contracts for decoupled ZAP/HKB; all evidence here is synthetic."""
from dataclasses import replace
import unittest

import numpy as np

from experiments.knowledge_core_unification.decoupled_hdc_zap.geometry import (
    Knowledge, GeometryComposer, Layout)
from experiments.knowledge_core_unification.decoupled_hdc_zap.zap import (
    ZoneActivationPattern, Chemistry, LearningEvidence, current_receipt, fixed_activation)
from experiments.knowledge_core_unification.decoupled_hdc_zap.hkb import (
    HypothesisBank, AcquisitionEvidence)


def key(seed=3):
    return Knowledge.from_vector(np.random.default_rng(seed).normal(size=64).astype(np.float32))


class ZAPTests(unittest.TestCase):
    def test_decoupled_causal_receipt_and_metabolism(self):
        h = key()
        identity = h.identity
        fields = tuple(f.tobytes() for f in h.fields)
        policy = ZoneActivationPattern(4, 64, 3, max_active=3)
        s0 = policy.initial_state()
        g1, s1 = policy.step(h, [1, 0, 0], Chemistry(), s0)
        g2, s2 = policy.step(h, [0, 1, 0], Chemistry(energy=.4), s1, remember=False)
        g3, _ = policy.step(h, [0, 0, 1], Chemistry(energy=0), s2, remember=False)
        self.assertEqual((g1.budget, g2.budget, g3.budget), (3, 1, 0))
        self.assertEqual((Chemistry(energy=.9).budget(2), Chemistry(energy=.6).budget(2),
                          Chemistry(energy=.1).budget(2)), (2, 1, 0))
        self.assertEqual(Chemistry(energy=.5, adenosine=1).budget(2), 0)
        self.assertEqual(g2.previous_event, g1.event_id)
        self.assertEqual(g2.tick, g1.tick + 1)
        self.assertEqual(s0.tick, 0)
        self.assertEqual(h.identity, identity)
        self.assertEqual(tuple(f.tobytes() for f in h.fields), fields)
        self.assertEqual(g1.knowledge_identity, h.identity)
        self.assertEqual(g2.knowledge_identity, h.identity)
        self.assertFalse(g3.weights.any())
        for array in (g1.weights, g1.posterior, s1.trace, policy.parameters):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        self.assertTrue(current_receipt(g1))
        self.assertFalse(current_receipt(g2))
        self.assertGreater(policy.receipt_bytes, 0)

    def test_delayed_feedback_gate_and_bounded_update(self):
        h = key()
        policy = ZoneActivationPattern(4, 64, 2, update_cap=.05)
        g, s = policy.step(h, [1, 0], Chemistry(), policy.initial_state())
        params = policy.parameters.copy()
        _future, _ = policy.step(h, [0, 1], Chemistry(), s, remember=False)
        self.assertFalse(policy.learn(g, 1, LearningEvidence("wrong")))
        self.assertFalse(policy.learn(g, 1, LearningEvidence(g.event_id, confidence=.2)))
        self.assertFalse(policy.learn(replace(g), 1, LearningEvidence(g.event_id)))
        np.testing.assert_array_equal(policy.parameters, params)
        result = policy.learn(g, 1, LearningEvidence(g.event_id))
        self.assertTrue(result.accepted)
        self.assertLessEqual(result.update_norm, .0500001)
        self.assertLessEqual(np.linalg.norm(policy.parameters - params), .050001)
        self.assertEqual(policy.parameter_version, 1)
        self.assertFalse(policy.learn(g, 1, LearningEvidence(g.event_id)))
        self.assertEqual(policy.parameter_version, 1)

    def test_matched_context_only_control_and_frozen_reads(self):
        h = key()
        a = ZoneActivationPattern(4, 64, 2, recurrent=True, seed=7)
        b = ZoneActivationPattern(4, 64, 2, recurrent=False, seed=7)
        self.assertEqual(a.parameter_bytes, b.parameter_bytes)
        ga, sa = a.step(h, [1, 0], Chemistry(), a.initial_state(), remember=False)
        gb, sb = b.step(h, [1, 0], Chemistry(), b.initial_state(), remember=False)
        np.testing.assert_array_equal(ga.posterior, gb.posterior)
        ga2, _ = a.step(h, [0, 0], Chemistry(), sa, remember=False)
        gb2, _ = b.step(h, [0, 0], Chemistry(), sb, remember=False)
        self.assertGreater(np.max(np.abs(ga2.posterior - gb2.posterior)), 1e-6)
        self.assertEqual(a.receipt_bytes, 0)
        self.assertEqual(b.receipt_bytes, 0)
        with self.assertRaises(ValueError):
            a.step(h, [0, 0], Chemistry(), sb)
        with self.assertRaises(ValueError):
            a.step(h, [0, 0], Chemistry(), replace(sa))
        self.assertFalse(a.learn(ga2, 0, LearningEvidence(ga2.event_id)))

    def test_expiry_and_immutable_state(self):
        h = key()
        p = ZoneActivationPattern(2, 64, 1, max_feedback_age=1)
        g, s = p.step(h, [1], Chemistry(), p.initial_state())
        for _ in range(2):
            _, s = p.step(h, [1], Chemistry(), s, remember=False)
        self.assertFalse(current_receipt(g))
        self.assertFalse(p.learn(g, 0, LearningEvidence(g.event_id)))
        self.assertEqual(p.pending_bytes, 0)
        self.assertEqual(p.receipt_bytes, 0)


class HKBTests(unittest.TestCase):
    def setUp(self):
        self.h = key()
        self.value = np.ones(256, np.float32)

    def test_incompatible_contexts_stay_distinct(self):
        bank = HypothesisBank(3, 3)
        self.assertTrue(bank.seed(0, self.h, self.value, "a"))
        self.assertTrue(bank.seed(1, self.h, -self.value, "b"))
        self.assertTrue(bank.seed(2, self.h, self.value * 5, "inactive"))
        digest = bank.digest
        g = fixed_activation(3, (0, 1))
        recall = bank.recall(self.h, g)
        self.assertEqual(recall.zones_read, (0, 1))
        self.assertEqual(recall.records_scored, 2)
        self.assertEqual(len(recall), 2)
        self.assertEqual({r.hypothesis_id for r in recall}, {"a", "b"})
        self.assertEqual({r.zone for r in recall}, {0, 1})
        for r in recall:
            np.testing.assert_allclose(r.field_scores, (1., 1., 1.), atol=1e-12)
        self.assertTrue(np.array_equal(recall[0].payload, -recall[1].payload))
        self.assertFalse(np.any((recall[0].payload + recall[1].payload) / 2))
        self.assertEqual(bank.digest, digest)
        for r in recall:
            with self.assertRaises(ValueError):
                r.payload.setflags(write=True)

    def test_sparse_field_operator_and_stat_accounting(self):
        bank = HypothesisBank(2, 3, composer=GeometryComposer(Layout(), width=256, direct_width=128))
        bank.seed(0, self.h, self.value, "a")
        bank.seed(1, self.h, self.value, "b")
        g = fixed_activation(2, (0,))
        q2 = self.h.with_field(0, -self.h.fields[0]).with_field(2, -self.h.fields[2])
        r1 = bank.recall(self.h, g, active_fields=(False, True, False))
        r2 = bank.recall(q2, g, active_fields=("relation",))
        self.assertEqual(r1.active_fields, (1,))
        self.assertIsNone(r1[0].field_scores[0])
        self.assertAlmostEqual(r1[0].field_scores[1], 1.)
        self.assertIsNone(r1[0].field_scores[2])
        self.assertAlmostEqual(r1[0].geometry_score, r2[0].geometry_score)
        self.assertEqual(r1.operator_calls, 2)  # query + one record, no inactive page
        self.assertEqual(r1.active_pairs, 0)
        self.assertEqual(r1.fft_forward_calls, 0)
        all_fields = bank.recall(self.h, g)
        self.assertEqual(all_fields.active_pairs, 6)
        self.assertGreater(all_fields.fft_forward_calls, 0)
        self.assertGreater(all_fields.array_bytes_read, r1.array_bytes_read)
        self.assertEqual(bank.key_bytes, 2 * 64 * 4)
        self.assertEqual(bank.value_bytes, 2 * 256 * 4)
        self.assertEqual(bank.payload_bytes, 2 * 320 * 4)

    def test_local_copy_on_write_and_retention(self):
        policy = ZoneActivationPattern(3, 64, 1, max_active=3)
        bank = HypothesisBank(3, 2, activation_policy=policy)
        g, s = policy.step(self.h, [1], Chemistry(), policy.initial_state())
        z = g.active_zones[0]
        self.assertTrue(bank.seed(z, self.h, self.value, "old"))
        old = bank.records[0]
        digest = bank.digest
        # A conflicting hypothesis is acknowledged only as a distinct revision.
        e = AcquisitionEvidence(g.event_id, z)
        self.assertFalse(bank.acquire(z, self.h, -self.value, "old", e, g))
        self.assertEqual(bank.digest, digest)
        self.assertFalse(bank.acquire(z, self.h, -self.value, "new", replace(e, protection_passed=False), g))
        result = bank.acquire(z, self.h, -self.value, "new", e, g, parent_id=old.record_id)
        self.assertTrue(result)
        self.assertNotEqual(result.digest_before, result.digest_after)
        self.assertEqual(bank.record_count, 2)
        self.assertEqual(bank.records[0].record_id, old.record_id)
        np.testing.assert_array_equal(bank.records[0].payload, old.payload)
        self.assertEqual(bank.records[1].parent_id, old.record_id)
        self.assertFalse(bank.acquire(z, self.h, self.value, "replay", e, g))
        self.assertFalse(bank.seed((z+1)%3, self.h, self.value, "bypass"))
        # Capacity refuses additional writes without erasing any record.
        g2, _ = policy.step(self.h, [1], Chemistry(), s)
        before = bank.digest
        result = bank.acquire(z, self.h, self.value, "third",
                              AcquisitionEvidence(g2.event_id, z), g2)
        self.assertEqual(result.status, "capacity_protected")
        self.assertEqual(bank.digest, before)

    def test_forged_stale_foreign_and_nonlocal_acquisition(self):
        policy = ZoneActivationPattern(3, 64, 1, max_active=1, max_feedback_age=1)
        foreign = ZoneActivationPattern(3, 64, 1, max_active=1, max_feedback_age=1)
        bank = HypothesisBank(3, 3, activation_policy=policy)
        g, state = policy.step(self.h, [1], Chemistry(), policy.initial_state())
        z = g.active_zones[0]
        e = AcquisitionEvidence(g.event_id, z)
        before = bank.digest
        self.assertEqual(bank.acquire(z, self.h, self.value, "fake", e, replace(g)).status,
                         "forged_or_expired_receipt")
        self.assertFalse(bank.acquire((z+1)%3, self.h, self.value, "nonlocal", e, g))
        self.assertFalse(bank.acquire(z, key(4), self.value, "wrong-key", e, g))
        self.assertFalse(bank.acquire(z, self.h, self.value, "fixed", e, fixed_activation(3, (z,))))
        gf, _ = foreign.step(self.h, [1], Chemistry(), foreign.initial_state())
        zf = gf.active_zones[0]
        self.assertEqual(bank.acquire(zf, self.h, self.value, "foreign",
                                     AcquisitionEvidence(gf.event_id, zf), gf).status, "foreign_owner")
        for _ in range(2):
            _, state = policy.step(self.h, [1], Chemistry(), state, remember=False)
        self.assertEqual(bank.acquire(z, self.h, self.value, "stale", e, g).status,
                         "forged_or_expired_receipt")
        read, _ = policy.step(self.h, [1], Chemistry(), state, remember=False)
        self.assertFalse(bank.acquire(read.active_zones[0], self.h, self.value, "read-only",
                                     AcquisitionEvidence(read.event_id, read.active_zones[0]), read))
        self.assertEqual(bank.digest, before)
        self.assertEqual(bank.record_count, 0)

    def test_metabolic_abstention_no_memory_reads(self):
        policy = ZoneActivationPattern(3, 64, 2, max_active=2)
        bank = HypothesisBank(3, 2)
        bank.seed(0, self.h, self.value, "old")
        g, _ = policy.step(self.h, [1, 0], Chemistry(energy=0), policy.initial_state())
        recall = bank.recall(self.h, g)
        self.assertEqual(recall.zones_read, ())
        self.assertEqual(recall.records_scored, 0)
        self.assertEqual(recall.array_bytes_read, 0)
        self.assertFalse(policy.learn(g, 0, LearningEvidence(g.event_id)))
        self.assertFalse(bank.acquire(0, self.h, self.value, "new",
                                     AcquisitionEvidence(g.event_id, 0), g))


if __name__ == "__main__":
    unittest.main()
