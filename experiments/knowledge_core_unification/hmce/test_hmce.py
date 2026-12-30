"""Run via the shared UKC pure smoke entry point."""

import unittest

import numpy as np
from knowledge_core import Cue, Evidence, KnowledgeCore

from experiments.knowledge_core_unification.hmce import (
    AXES,
    BLOCKS,
    HMCE,
    INDEX,
    KINDS,
    Classifier,
    Code,
    Measure,
    Profile,
    Revision,
)

E = np.eye(64)


class GeometryTests(unittest.TestCase):
    def test_inventories(self):
        self.assertEqual(len(INDEX), 64)
        self.assertEqual(len(KINDS), 64)
        self.assertEqual(len(BLOCKS), 8)
        self.assertEqual([len(a) for a in AXES.values()], [8] * 8)
        self.assertEqual((INDEX["gap"], INDEX["agent"], INDEX["phatic"]), (7, 8, 63))
        values = {
            "reference": "id",
            "unit": 0.3,
            "signed": -0.2,
            "set": {"one", "two"},
            "boolean": False,
            "measure": Measure(5, "s"),
            "revision": Revision(1, "v0"),
        }
        p = Profile(dict.fromkeys(INDEX, 1), **{k: values[v] for k, v in KINDS.items()})
        self.assertAlmostEqual(Code(E[1], p).match(Code(E[1], p)).score, 1)

    def test_no_aliasing_or_loss_of_missingness(self):
        raw = {"hub": 1, "bridge": 0.7, "anomaly": 0}
        domains = {"physics"}
        x = E[0].copy()
        p = Profile(raw, domain=domains, confidence=0.9)
        row = Code(x, p)
        domains.clear()
        x.fill(0)
        raw.clear()
        self.assertEqual(dict(p.fields)["domain"], {"physics"})
        self.assertAlmostEqual(np.linalg.norm(row.fiber("bridge")), 0.4)
        self.assertIsNone(row.fiber("core"))
        np.testing.assert_array_equal(row.fiber("anomaly"), -row.fiber("hub"))
        with self.assertRaises(ValueError):
            row.x.setflags(write=True)
        self.assertIsNone(Code(E[1], p.revise({"hub": None})).fiber("hub"))

    def test_typed_measurement(self):
        q = Code(E[0], Profile(measure=Measure(100, "C", 0.25)))
        for v, expected in (
            (Measure(100.2, "C"), 1),
            (Measure(100, "K"), -1),
            (Measure(101, "C"), -1),
        ):
            self.assertEqual(q.match(Code(E[0], Profile(measure=v))).state, expected)
        self.assertEqual(q.match(Code(E[0], Profile())).state, 0)
        self.assertEqual(
            Code(E[0], Profile(valence=-1)).match(Code(E[0], Profile(valence=1))).state,
            -1,
        )

    def test_reject_invalid_types(self):
        for build in (
            lambda: Profile({"fake": 0}),
            lambda: Profile({"hub": True}),
            lambda: Profile(domain="physics"),
            lambda: Profile(frequency=1),
            lambda: Profile(confidence=np.nan),
            lambda: Profile(priority=2),
            lambda: Profile(bad=3),
            lambda: Profile(executable=1),
            lambda: Revision(-1),
            lambda: Measure(5, "s", -1),
            lambda: Profile().revise({"bad": None}),
        ):
            with self.assertRaises(ValueError):
                build()
        for bad in (E[0, :3], np.zeros(64), np.full(64, np.inf), E[0].astype(complex)):
            with self.assertRaises(ValueError):
                Code(bad, Profile())

    def test_virtual_product_and_axis_balance(self):
        x = Code(E[1], Profile({"hub": 1, "bridge": 0.8, "cycle": 0}))
        y = Code(E[2], Profile({"hub": 0.3, "bridge": 0.7, "cycle": 1}))
        terms = {k: x.fiber(k) @ y.fiber(k) for k, _ in x.profile.categories}
        self.assertAlmostEqual(
            x.match(y).typed,
            ((terms["hub"] + terms["bridge"]) / 1.6 + terms["cycle"]) / 2,
        )
        self.assertEqual(x.match(Code(E[1], Profile())).typed, 0)
        self.assertIsNone(Code(E[1], Profile()).match(x).typed)

    def test_projection_is_local_and_fixed_width(self):
        a = Code(E[1], Profile({"agent": 1}))
        b = Code(E[1], Profile({"patient": 1}))
        self.assertFalse(np.array_equal(a.compact(), b.compact()))
        self.assertAlmostEqual(np.linalg.norm(a.compact()), 1)
        np.testing.assert_array_equal(a.compact(), a.compact())
        np.testing.assert_array_equal(Code(E[1], Profile()).compact(), E[1])

    def test_fit_masks_and_conflict_gate(self):
        rows = [
            Code(
                E[i] + 0.1 * E[j],
                Profile({"hub": i, "bridge": i, "leaf": 1}, confidence=1),
            )
            for i in range(2)
            for j in (2, 3)
        ]
        base = Classifier(rows).predict(E[1])
        self.assertEqual(set(dict(base.categories)), {"hub", "bridge"})
        self.assertGreater(dict(base.categories)["hub"], 0.8)
        for blocker in (
            Profile({"hub": 0, "gap": 1}, confidence=1),
            Profile({"hub": 0}, confidence=1, contradiction=1),
            Profile({"hub": 0}),
            Profile({"hub": 0}, confidence=0),
        ):
            self.assertEqual(
                Classifier(rows + [Code(E[1], blocker)]).predict(E[1]), base
            )
        self.assertEqual(Classifier(rows[:-1]).predict(E[1]), Profile())


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.k = KnowledgeCore(roles=("term", "meaning"))
        self.mem = HMCE(self.k)
        for name in ("ядро", "atom", "os", "argument"):
            self.k.add_anchor(name, E[0])
        self.q = self.cue("A")
        self.add("A", "o1", "atom")
        self.add("A", "o2", "os")
        self.p = Profile({"core": 1, "micro": 1}, domain={"physics"}, confidence=1)
        self.t = Profile({"core": 1, "micro": 0}, domain={"computing"}, confidence=1)

    def cue(self, scope):
        pairs = ((scope + "q1", "first"), (scope + "q2", "second"))
        for e, g in pairs:
            self.k.observe_cue(scope, "q", "term", "ядро", e, g)
        return (Cue("term", "ядро", pairs, "q"),)

    def add(self, scope, o, identity, polarity=1, groups=("first", "second")):
        for i, g in enumerate(groups):
            self.k.observe(
                Evidence(
                    scope,
                    scope + o + str(i),
                    o,
                    str(i),
                    g,
                    -1,
                    "append",
                    (("term", "ядро"), ("meaning", identity)),
                    polarity,
                )
            )

    def annotate(self):
        self.mem.annotate("A", "o1", "meaning", self.p)
        self.mem.annotate("A", "o2", "meaning", self.t)

    def route(self, hints=None):
        return self.mem.query("A", self.q, "meaning", E[0], hints)

    def test_equal_anchors_tie_clarification_and_disambiguation(self):
        before = self.k.query("A", self.q, "meaning")
        self.assertEqual(self.route().status, "incomplete_profiles")
        self.annotate()
        tie = self.route()
        self.assertIsNone(tie.hypothesis)
        self.assertEqual(tie.question, "category.micro")
        self.assertEqual(self.route(Profile({"micro": 0})).hypothesis, "os")
        choice = self.route(Profile(domain={"physics"}))
        self.assertEqual(choice.hypothesis, "atom")
        self.assertEqual(choice.answer, before)
        self.assertIsNone(choice.answer.identity)
        self.assertFalse(choice.answer.execution_permitted)

    def test_revision_and_immutable_address(self):
        self.annotate()
        old = self.k.anchors.digest("atom")
        for rev in (-1, 1, False):
            with self.assertRaises(ValueError):
                self.mem.annotate("A", "o1", "meaning", self.t, expected=rev)
        self.mem.annotate(
            "A", "o1", "meaning", self.p.revise(contradiction=1), expected=0
        )
        self.assertEqual(self.route().status, "review_evidence")
        self.k.add_anchor("new", E[2])
        self.assertEqual(old, self.k.anchors.digest("atom"))

    def test_scope_and_occurrence_not_identity(self):
        self.annotate()
        self.add("B", "o1", "atom")
        self.assertIsNone(self.mem.current("B", "o1", "meaning"))
        self.assertIsNone(self.mem.current("A", "o1", "term"))
        self.add("A", "o3", "atom")
        self.assertEqual(self.route().status, "incomplete_profiles")
        self.mem.annotate("A", "o3", "meaning", self.p)
        self.assertEqual(self.route(Profile({"micro": 1})).hypothesis, "atom")

    def test_unqualified_and_negative_never_annotated(self):
        self.add("A", "weak", "argument", groups=("a", "a"))
        self.add("A", "neg", "atom", polarity=-1)
        for o in ("weak", "neg", "missing"):
            with self.assertRaises(ValueError):
                self.mem.annotate("A", o, "meaning", self.p)
        self.assertEqual(self.route().status, "conflict")

    def test_forgeries_and_weak_alternative(self):
        self.annotate()
        fake = (Cue("term", "ядро", (("a", "x"), ("b", "y")), "q"),)
        self.assertEqual(
            self.mem.query("A", fake, "meaning", E[0]).status, "candidate_only"
        )
        self.add("A", "weak", "argument", groups=("same", "same"))
        self.assertEqual(self.route().status, "insufficient_evidence")

    def test_conflict_repair_requires_new_annotation(self):
        self.annotate()
        for rev, value in enumerate(("os", "atom")):
            self.k.observe(
                Evidence(
                    "A",
                    f"fix{rev}",
                    "o1",
                    "0",
                    "first",
                    rev,
                    "replace",
                    (("term", "ядро"), ("meaning", value)),
                )
            )
            self.assertIsNone(self.mem.current("A", "o1", "meaning"))
            self.assertEqual(
                self.route().status, ("conflict", "incomplete_profiles")[rev]
            )
        self.mem.annotate("A", "o1", "meaning", self.p, expected=0)
        self.assertEqual(self.route(Profile({"micro": 1})).hypothesis, "atom")

    def test_retraction_invalidates_learned_geometry(self):
        for i in range(4):
            if i >= 2:
                self.add("A", "o" + str(i + 1), "atom" if i % 2 == 0 else "os")
            self.mem.annotate(
                "A",
                "o" + str(i + 1),
                "meaning",
                [self.p, self.t][i % 2],
                signal=E[i % 2] + E[5 + i] * 0.1,
            )
        result = self.mem.classify("A", "meaning", E[0])
        self.assertGreater(dict(result.categories)["micro"], 0.8)
        self.k.observe(Evidence("A", "remove", "o1", "0", "first", 0, "retract"))
        self.assertEqual(self.mem.classify("A", "meaning", E[0]), Profile())

    def test_observed_remains_observed(self):
        self.add("B", "o", "os")
        q = self.cue("B")
        r = self.mem.query("B", q, "meaning", E[0], self.p)
        self.assertEqual(r.answer, self.k.query("B", q, "meaning"))
        self.assertEqual(r.answer.identity, "os")
        self.assertIsNone(r.hypothesis)

    def test_role_reversal_changes_only_typed_signal(self):
        k = KnowledgeCore(roles=("frame", "who", "whom", "effect"))
        for i, name in enumerate(("scene", "a", "b", "out1", "out2")):
            k.add_anchor(name, E[i])
        m = HMCE(k)
        p = Profile({"agent": 1, "patient": 1}, confidence=1)
        for o, x, y in (("out1", "a", "b"), ("out2", "b", "a")):
            for w in ("w0", "w1"):
                k.observe(
                    Evidence(
                        "s",
                        o + w,
                        o,
                        w,
                        w,
                        -1,
                        "append",
                        tuple(zip(k.roles, ("scene", x, y, o))),
                    )
                )
            m.annotate(
                "s",
                o,
                "effect",
                p,
                signal=E[0],
                bindings={"agent": "who", "patient": "whom"},
            )
        refs = (("e1", "w0"), ("e2", "w1"))
        for e, w in refs:
            k.observe_cue("s", "q", "frame", "scene", e, w)
        cues = (Cue("frame", "scene", refs, "q"),)
        self.assertIsNone(m.query("s", cues, "effect", E[0], p).hypothesis)
        for x, y, wanted in ((1, 2, "out1"), (2, 1, "out2")):
            r = m.query(
                "s",
                cues,
                "effect",
                E[0],
                p,
                directions={"agent": E[x], "patient": E[y]},
            )
            self.assertEqual(r.hypothesis, wanted)
            self.assertEqual(r.answer.status, "ambiguous")
        with self.assertRaises(ValueError):
            m.annotate(
                "s", "out1", "effect", p, expected=0, bindings={"agent": "effect"}
            )
        with self.assertRaises(ValueError):
            Code(E[0], p, {"unknown": E[0]})

    def test_partial_revision_keeps_orientation(self):
        x = np.arange(64) + 0.25
        record = self.mem.annotate(
            "A", "o1", "meaning", self.p, signal=x, bindings={"core": "term"}
        )
        updated = self.mem.revise("A", "o1", "meaning", expected=0, confidence=0.5)
        np.testing.assert_array_equal(record.code.x, updated.code.x)
        np.testing.assert_array_equal(
            record.code.fiber("core"), updated.code.fiber("core")
        )
        self.assertEqual(updated.code.profile.gain, 0.5)
        with self.assertRaises(ValueError):
            self.mem.revise("A", "o1", "meaning", expected=0, confidence=1)

    def test_negative_in_another_occurrence_blocks_training(self):
        self.annotate()
        self.add("A", "elsewhere", "atom", polarity=-1)
        self.assertIsNone(self.mem.current("A", "o1", "meaning"))
        self.assertEqual(self.mem.current("A", "o2", "meaning").code.profile, self.t)

    def test_gap_detection_does_not_teach_missing_fact(self):
        rows = [
            Code(E[i], Profile({"gap": i, "hub": i}, confidence=1))
            for i in [0, 0, 1, 1]
        ]
        predicted = dict(Classifier(rows).predict(E[1]).categories)
        self.assertGreater(predicted["gap"], 0.8)
        self.assertNotIn("hub", predicted)

    def test_uncertain_prediction_is_questionable(self):
        self.annotate()
        estimate = Profile({"micro": 0.51})
        before = self.mem.query("A", self.q, "meaning", E[0], estimate=estimate)
        self.assertEqual(before.question, "category.micro")
        after = self.mem.query(
            "A", self.q, "meaning", E[0], Profile({"micro": 0}), estimate=estimate
        )
        self.assertEqual(after.hypothesis, "os")
        self.assertEqual(after.answer, before.answer)
        with self.assertRaises(ValueError):
            self.mem.query("A", self.q, "meaning", E[0], estimate=self.p)
