"""HKB-04 regression tests. No trained data, remote files or runtime hooks."""

import unittest
from dataclasses import replace

import numpy as np

from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import (
    HOME,
    PATHS,
    ROLES,
    calibration,
    read_packet,
    record,
    report,
    target,
    world,
)
from experiments.knowledge_core_unification.hkb.contract import (
    LABELS,
    Query,
    decode,
    encode,
)
from experiments.knowledge_core_unification.hkb.joint import joint_current, joint_read
from experiments.knowledge_core_unification.hkb.superposition import (
    Memory,
    Page,
    address,
    basis,
    values,
)
from experiments.knowledge_core_unification.hkb.test_alternatives import (
    MIX,
    P,
    Q,
    fixture,
)
from experiments.knowledge_core_unification.hkb.test_alternatives import (
    world as alternatives_world,
)
from experiments.knowledge_core_unification.hkb.trajectory import (
    components,
    freeze,
    signal,
    trajectory_current,
    travel,
)

WHO = "held-0"
AB = PATHS[0]


class JointReadTests(unittest.TestCase):
    def test_alternatives_remain_correlated(self):
        body, _ = alternatives_world()
        for pairs, expected in (
            ([(P, P), (Q, Q)], (0.5, 0, 0.5)),
            ([(P, Q), (Q, P)], (0, 1, 0)),
        ):
            result = joint_read(body, encode(fixture(pairs)))
            self.assertEqual(len(result.cues), 2)
            self.assertEqual(result.facts.evidence.status, "unknown")
            self.assertEqual(result.facts.micro_mask, 0)
            self.assertNotEqual(result.inferred_mask, 0)
            np.testing.assert_allclose(result.inferred[0].weights, expected, atol=1e-7)
            self.assertFalse(decode(result.wire())["execution_permitted"])
        self.assertFalse(joint_read(body, encode(fixture([(MIX, MIX)]))).inferred)

    def test_current_masks_and_disagreement(self):
        w = world(9413, 2)
        q = w.queries[WHO]
        result = joint_read(w.body, q)
        self.assertTrue(joint_current(w.body, q, result))
        self.assertEqual(result.facts.micro_mask.bit_count(), 4)
        self.assertEqual(result.facts.micro_mask, result.facts.level_mask)
        self.assertEqual(result.facts.unknown_mask.bit_count(), 60)
        self.assertEqual(
            decode(result.wire())["facts"]["level_mask"], hex(result.facts.level_mask)
        )
        row = decode(report("obs-" + WHO, "red", WHO, w.states[WHO], 1))
        label = next(iter(row["after_levels"]))
        row["after_levels"][label] += 1
        w.body.write(encode(row), expected_prior=0)
        self.assertFalse(joint_current(w.body, q, result))
        changed = joint_read(w.body, q)
        self.assertEqual(changed.facts.conflict_mask.bit_count(), 1)
        self.assertEqual(changed.facts.paired.mask.bit_count(), 3)
        self.assertEqual(changed.facts.micro_mask.bit_count(), 4)
        self.assertEqual(changed.facts.level_mask.bit_count(), 3)
        with self.assertRaises(ValueError):
            w.body.write(result.wire())

    def test_uncertain_stream_a_cannot_admit_facts(self):
        w = world(9413, 2)
        prior = w.body.dumps()
        frame = joint_read(w.body, read_packet(WHO, uncertain=True))
        self.assertEqual(frame.facts.evidence.status, "uncertain")
        self.assertFalse(frame.inferred or frame.facts.paired.rows)
        self.assertEqual(w.body.dumps(), prior)


class DistributedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b, cls.maps, _ = calibration(9413)
        cls.model = freeze(b, HOME, ("a", "b"))

    def setUp(self):
        self.w = world(9413, 4)
        self.b = self.w.body
        self.q = self.w.queries[WHO]
        self.m = Memory.acquire(self.b, ("sense",))

    def test_soft_states_and_inverse(self):
        for who, q in self.w.queries.items():
            r = travel(self.m, self.model, q, AB)
            self.assertEqual(r.status, "inferred")
            self.assertFalse(r.execution_permitted)
            truth = target(self.w.states[who], AB, self.maps)
            self.assertEqual(r.inferred_mask.bit_count(), 4)
            for label, p in r.inferred:
                np.testing.assert_allclose(p, truth[LABELS.index(label)], atol=1e-10)
            reverse = travel(self.m, self.model, q, AB, inverse=True)
            z = signal(reverse.recovered, 256)
            for law in self.model.laws[::-1]:
                z = law.transform(z, basis(256), True)
            self.assertEqual(components(z), reverse.inferred)
            for law in self.model.laws:
                z = law.transform(z, basis(256))
            np.testing.assert_allclose(z, signal(r.recovered, 256), atol=1e-10)

    def test_bound_vector_is_causal_and_held_content_is_absent_from_directory(self):
        (page,) = self.m.pages
        self.assertEqual(set(vars(page.slots[0])), {"key", "mask", "proof"})
        self.assertEqual(page.vector.size, 256)
        self.assertFalse(page.vector.flags.writeable)
        # With completely unchanged Atlas and directory, remove M's signal.
        zero = Page(page.slots, bytes(len(page.signal)))
        self.assertIsNone(zero.unbind(self.m.seed))
        altered = replace(self.m, pages=(zero,))
        r = travel(altered, self.model, self.q, AB)
        self.assertEqual(r.status, "interference")
        self.assertFalse(r.inferred)
        self.assertEqual(r.facts.evidence.status, "observed")
        self.assertIsNone(page.unbind(37))

    def test_live_corrections_with_independent_parameters(self):
        r = travel(self.m, self.model, self.q, AB)
        self.assertTrue(trajectory_current(self.m, self.model, r))
        state = self.w.states["held-2"]
        for i, g in enumerate(("red", "blue")):
            self.b.write(report("obs-" + WHO, g, WHO, state, 1), expected_prior=0)
            self.assertFalse(self.m.current())
            self.assertEqual(travel(self.m, self.model, self.q, AB).status, "stale")
            self.m = self.m.refresh()
            t = travel(self.m, self.model, self.q, AB)
            self.assertEqual(t.status, ("disputed_field", "inferred")[i])
            self.assertFalse(trajectory_current(self.m, self.model, r))
        self.assertNotEqual(t.inferred, r.inferred)
        self.assertEqual(t.theta, r.theta)
        self.assertNotEqual(t.memory, r.memory)
        restored = Memory.acquire(KnowledgeBody.restore(self.b.snapshot()), ("sense",))
        self.assertEqual(restored.generation, self.m.generation)
        self.assertEqual(travel(restored, self.model, self.q, AB), t)
        with self.assertRaises(ValueError):
            self.b.write(t.wire())

    def test_incomplete_overlap_and_scope(self):
        self.b.revoke(self.w.receipts[WHO][0])
        m = self.m.refresh()
        self.assertEqual(
            travel(m, self.model, self.q, AB).status, "insufficient_evidence"
        )
        self.b.revoke(self.w.receipts[WHO][1])
        self.assertEqual(travel(m.refresh(), self.model, self.q, AB).status, "unknown")
        q = read_packet(WHO, place=("lab", "south", 7))
        record(self.b, "south", WHO, self.w.states[WHO], place=("lab", "south", 7))
        self.assertEqual(travel(m.refresh(), self.model, q, AB).status, "wrong_context")
        record(self.b, "group", WHO, self.w.states[WHO], groups=("fit-p", "fit-q"))
        self.assertEqual(
            travel(m.refresh(), self.model, self.q, AB).status, "group_overlap"
        )

    def test_address_aliases_and_architecture_boundaries(self):
        r = travel(self.m, self.model, self.q, AB)
        self.assertEqual(r.status, "inferred")
        paraphrase = read_packet(WHO, provenance="different")
        self.assertEqual(
            r.inferred, travel(self.m, self.model, paraphrase, AB).inferred
        )
        self.assertNotEqual(
            r.inferred, travel(self.m, self.model, self.q, AB[::-1]).inferred
        )
        self.assertEqual(
            travel(self.m, self.model, self.q, ("missing",)).status, "unknown_relation"
        )
        self.assertEqual(
            travel(self.m, self.model, read_packet(WHO, reverse=True), AB).status,
            "unknown",
        )
        self.assertEqual(
            travel(self.m, self.model, read_packet(WHO, uncertain=True), AB).status,
            "uncertain",
        )
        with self.assertRaises(ValueError):
            travel(self.m, self.model, self.q, AB * 3)
        with self.assertRaises(ValueError):
            Memory.acquire(self.b, ("sense",), width=384)

    def test_soft_conditioning_changes_only_inference(self):
        packet = self.w.queries["held-1"]
        r = travel(self.m, self.model, packet, AB)
        i, level, _ = r.recovered.rows[0]
        q = decode(packet)
        q.update(micro={LABELS[i]: P}, levels={LABELS[i]: level})
        q["cue64"][i] = 1.0
        t = travel(self.m, self.model, encode(q), AB)
        self.assertEqual(t.recovered, r.recovered)
        self.assertEqual(t.facts.paired, r.facts.paired)
        self.assertNotEqual(t.inferred, r.inferred)
        q["levels"][LABELS[i]] = (level + 2) % 64
        self.assertEqual(
            travel(self.m, self.model, encode(q), AB).status, "incompatible_cue"
        )

    def test_split_retains_early_and_late_fields(self):
        large = world(9431, 25)
        m = Memory.acquire(large.body, ("sense",))
        self.assertGreater(len(m.pages), 1)
        self.assertEqual(m.allocation()["slots"], 25)
        for key in ("held-0", "held-24"):
            q = large.queries[key]
            status, field = m.recover(address(Query.parse(q)))
            self.assertEqual(status, "recovered")
            np.testing.assert_allclose(
                values(field),
                values(joint_read(large.body, q).facts.paired),
                atol=1e-10,
            )

    def test_no_inferred_unseen_axis(self):
        b = KnowledgeBody("out", ["sensor", WHO], {"sense": ROLES})
        record(b, "new", WHO, {0: (1.0, 0.0, 0.0)})
        r = travel(Memory.acquire(b, ("sense",)), self.model, self.q, AB)
        self.assertEqual((r.status, r.failed_step), ("unsupported", 1))
        self.assertFalse(r.inferred)

    def test_stale_training_is_not_a_valid_operator(self):
        training, _, _ = calibration(9431)
        p = freeze(training, HOME, ("a", "b"))
        from experiments.knowledge_core_unification.hkb.body import _receipt

        training.revoke(_receipt(next(iter(training._active.values()))[0]))
        self.assertEqual(travel(self.m, p, self.q, AB).status, "stale")
        with self.assertRaises(ValueError):
            freeze(training, HOME, ("a", "b"))


class ReadPlanTests(unittest.TestCase):
    def test_inverse_contains_no_stored_values(self):
        from experiments.knowledge_core_unification.hkb.readplan import ReadPlan

        w = world(9437, 4)
        b = w.body
        key = address(Query.parse(w.queries[WHO]))
        m = Memory.acquire(b, ("sense",))
        reader = ReadPlan.compile(m, key)
        old = reader.recover(m, key)[1]
        updated = {k: tuple(np.roll(p, 1).tolist()) for k, p in w.states[WHO].items()}
        record(b, "obs-" + WHO, WHO, updated, 1)
        self.assertEqual(reader.recover(m, key)[0], "stale")
        m = m.refresh()
        self.assertEqual(reader, ReadPlan.compile(m, key))
        new = reader.recover(m, key)[1]
        self.assertFalse(np.allclose(values(old), values(new)))
        np.testing.assert_allclose(values(new), values(m.recover(key)[1]), atol=1e-10)
        other = address(Query.parse(w.queries["held-2"]))
        self.assertEqual(reader.recover(m, other)[0], "wrong_address")
        b.revoke(w.receipts["held-2"][0])
        self.assertEqual(reader.recover(m.refresh(), key)[0], "stale_layout")


class ErasureTests(unittest.TestCase):
    def test_microzone_constraint_after_known_erasures(self):
        from experiments.knowledge_core_unification.hkb.erasure import restore

        w = world(9491)
        m = Memory.acquire(w.body, ("sense",), seed=9491)
        (page,) = m.pages
        damaged = page.vector.copy()
        damaged[np.random.default_rng(9521).choice(256, 64, replace=False)] = np.nan
        recovered = restore(page.slots, m.seed, damaged)
        self.assertIsNotNone(recovered)
        for key in w.queries.values():
            expected = joint_read(w.body, key).facts.paired
            np.testing.assert_allclose(
                values(expected),
                values(recovered[address(Query.parse(key))]),
                atol=1e-8,
                rtol=0.0,
            )
        # 128 surviving numbers cannot determine 144 free coordinates.
        damaged[:128] = np.nan
        self.assertIsNone(restore(page.slots, m.seed, damaged))
        damaged[:] = np.nan
        self.assertIsNone(restore(page.slots, m.seed, damaged))
        self.assertTrue(m.current())
