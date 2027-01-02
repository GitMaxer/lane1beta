"""G11 regressions, negative controls and cross-module contracts."""
from dataclasses import replace
import unittest
import numpy as np

from hkb.connectome import Builder, Connectome
from hkb.coordinates import Axis
from hkb.witness import Source, Unresolved
from goa.assembly import assemble, remember, recall
from goa.atlas import Interpreter, State, Term
from goa.synthesis import Samples, partitions, synthesize
from goa.transition import Transition, request
from experiments.g11.worlds import World
from experiments.g11.transfer import frames, axes
from experiments.g11 import demo, followup


class SynthesisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World(31001, "two_pairs")
        cls.a, cls.b, cls.c, cls.test = map(cls.world.panel, range(4))
        cls.draft = synthesize(cls.a, cls.b)
        cls.chart = cls.draft.audit(cls.c)

    def test_feature_search(self):
        for size, n in enumerate((1, 2, 5, 15, 52), 1):
            choices = list(partitions(size))
            self.assertEqual(len(set(choices)), n)
            for layout in choices:
                self.assertEqual(sorted(i for g in layout for i in g), list(range(size)))

    def test_new_coordinates_and_fusion(self):
        f = self.chart.frame
        self.assertEqual(f.rank, 3)
        self.assertEqual(self.chart.axis.width, 3)
        self.assertEqual(sorted(map(len, f.patches[0].basis.groups)), [2, 2])
        self.assertEqual(f.patches[0].basis.kind, "quadratic")
        z = self.chart.encode(self.test.x, task=self.a.task)
        self.assertLess(float(np.max(np.abs(z@f.decoder+f.center-self.test.y))), .025)

    def test_each_chart_is_versioned(self):
        other = self.draft.audit(replace(self.c, source=Source("fresh")))
        self.assertNotEqual(other.axis.version, self.chart.axis.version)
        with self.assertRaises(ValueError):
            replace(self.chart, frame=replace(self.chart.frame, spread=7.))
        with self.assertRaises(ValueError):
            replace(self.draft, policy="linear")

    def test_incomplete_or_duplicate_training(self):
        with self.assertRaises(ValueError):
            replace(self.a, x=self.a.x[1:])
        with self.assertRaises(ValueError):
            replace(self.a, ids=(self.a.ids[1], *self.a.ids[1:]))
        with self.assertRaises(ValueError):
            replace(self.a, x=(self.a.x[1], *self.a.x[1:]))
        with self.assertRaises(ValueError):
            replace(self.a, x=((float("nan"),)*4, *self.a.x[1:]))

    def test_capture_is_immutable(self):
        raw = np.asarray(self.a.x)
        frozen = replace(self.a, x=raw)
        raw[:] = 0
        self.assertEqual(frozen.pin, self.a.pin)

    def test_cannot_audit_on_relatives(self):
        with self.assertRaises(ValueError):
            synthesize(self.a, replace(self.b, source=Source("renamed", (self.a.source.name,))))
        with self.assertRaises(ValueError):
            self.draft.audit(replace(self.c, source=self.b.source))
        with self.assertRaises(ValueError):
            self.draft.audit(replace(self.c, ids=self.a.ids[:len(self.c.ids)]))
        with self.assertRaises(ValueError):
            self.draft.audit(replace(self.c, x=self.a.x[:len(self.c.ids)]))

    def test_targets_and_calibration_are_distinct(self):
        with self.assertRaises(ValueError):
            replace(self.a.task, output=self.a.task.inputs[0])
        with self.assertRaises(ValueError):
            replace(self.a.task, inputs=(Axis("x", "1", "sphere", "1", 4),))
        with self.assertRaises(ValueError):
            self.draft.audit(replace(self.c, task=replace(self.c.task, context="other")))

    def test_scrambled_effects_fail(self):
        old = self.draft.key
        with self.assertRaises(Unresolved):
            self.draft.audit(replace(self.c, y=self.c.y[::-1]))
        self.assertEqual(self.draft.key, old)
        with self.assertRaises(Unresolved):
            synthesize(replace(self.a, y=(self.a.y[0],)*len(self.a.ids)), self.b)

    def test_support(self):
        with self.assertRaises(Unresolved):
            self.chart.encode([(100.,)*4], task=self.a.task)
        with self.assertRaises(Unresolved):
            self.chart.encode(self.test.x, task=replace(self.a.task, name="new"))
        with self.assertRaises(Unresolved):
            self.chart.encode(self.test.x, task=self.a.task, withdrawn=(self.c.source.name,))
        with self.assertRaises(ValueError):
            self.draft.audit(self.c, coverage=0)

    def test_gate_requires_both_sides(self):
        w = World(31001, "switch")
        model = synthesize(w.panel(0), w.panel(1))
        c = w.panel(2)
        gate = model.frame.cut
        ids = np.flatnonzero(gate.regions(np.asarray(c.x)))
        panel = Samples(c.task, c.source, tuple(c.ids[i] for i in ids),
                        np.asarray(c.x)[ids], np.asarray(c.y)[ids])
        with self.assertRaises(Unresolved):
            model.audit(panel)

    def test_known_bad_gate(self):
        report = followup.boundaries(31000, "switch")
        self.assertFalse(report["auto"]["accepted"])
        self.assertTrue(report["refined"]["good"])

    def test_independent_inputs_split(self):
        w = World(31002, "independent")
        f = synthesize(w.panel(0), w.panel(1)).audit(w.panel(2)).frame
        self.assertEqual(len(f.patches[0].basis.groups), 4)
        self.assertIsNone(f.cut)

    def test_radial_landmarks(self):
        w = World(31001, "smooth")
        f = synthesize(w.panel(0), w.panel(1)).audit(w.panel(2)).frame
        self.assertEqual(f.patches[0].basis.kind, "radial")
        self.assertTrue(f.patches[0].basis.radial)


class AssemblyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        w = World(31002, "pair")
        cls.draft = synthesize(w.panel(0), w.panel(1))
        cls.chart = cls.draft.audit(w.panel(2))
        cls.engine = Interpreter()
        cls.extra = Axis("cost", "1", "line", "1")
        builder = Builder()
        keys = []
        for i, x in enumerate(w.panel(3).x[:8]):
            key = builder.register("test", str(i), "object")
            for j, a in enumerate(w.task.inputs):
                a.attach(builder, key, x[2*j:2*j+2], sources=(f"channel{j}",))
            cls.extra.attach(builder, key, (i,), sources=("cost",))
            keys.append(key)
        cls.ids = tuple(keys)
        cls.graph = builder.freeze()

    def test_conditional_neighbours(self):
        raw = self.graph.pack()
        local = assemble(self.engine, self.graph, self.chart, self.ids, State(2),
                         extra=(Term(self.extra),))
        result = local.rank(self.engine, self.ids[0], self.ids[1:])
        self.assertEqual(result.status, "proposal")
        self.assertEqual(len(result.ranked[0].contributions), 2)
        self.assertEqual(raw, self.graph.pack())
        restored = Connectome.unpack(local.graph.pack(), expected=local.graph.version)
        self.assertTrue(restored.active(local.handle))
        self.assertEqual(restored.rows[local.handle].kind, "coordinate_system")
        with self.assertRaises(ValueError):
            local.rank(self.engine, self.ids[0], ["stranger"])

    def test_restore_definition_for_new_entities(self):
        for kind in ("smooth", "switch", "pair"):
            w = World(31001, kind)
            chart = synthesize(w.panel(0), w.panel(1)).audit(w.panel(2))
            b = Builder()
            handle = remember(b, chart)
            existing = b.freeze()
            snapshot = Connectome.unpack(existing.pack(), expected=existing.version)
            recovered = recall(snapshot, handle)
            self.assertEqual(recovered, chart)
            self.assertEqual(recovered.frame.evaluate(w.inputs(3))[0].tolist(),
                             chart.frame.evaluate(w.inputs(3))[0].tolist())
            with self.assertRaises(Unresolved):
                recall(snapshot.without(w.panel(2).source.name), handle)

    def test_native_roles_and_budget(self):
        for state in (State(1), State(2, (("object", 1.),))):
            with self.assertRaises(Unresolved):
                assemble(self.engine, self.graph, self.chart, self.ids, state)
        with self.assertRaises(TypeError):
            assemble(self.engine, self.graph, self.draft, self.ids, State(2))

    def test_derived_coordinates_follow_revocation(self):
        local = assemble(self.engine, self.graph, self.chart, self.ids, State(2))
        def rank(graph):
            return self.engine.rank(graph, local.question, local.state, self.ids[0], self.ids[1:])
        original = rank(local.graph)
        self.assertIsNotNone(original.best)
        for group in ("channel0", "channel1", *self.chart.origin.groups):
            self.assertIsNone(rank(local.graph.without(group)).best)
        self.assertEqual(rank(local.graph), original)
        with self.assertRaises(Unresolved):
            assemble(self.engine, self.graph.without(*self.chart.origin.groups),
                     self.chart, self.ids, State(2))

    def test_missing_and_conflicting_evidence(self):
        local = assemble(self.engine, self.graph.without("channel1"), self.chart,
                         self.ids, State(2))
        self.assertEqual(local.skipped, self.ids)
        b = Builder(self.graph)
        self.chart.frame.task.inputs[0].attach(b, self.ids[0], (7., 8.), sources=("bad",))
        ctx = assemble(self.engine, b.freeze(), self.chart, self.ids, State(2))
        self.assertEqual(ctx.skipped, (self.ids[0],))
        self.assertIsNone(ctx.rank(self.engine, self.ids[0], self.ids[1:]).best)

    def test_injection_and_target_leak(self):
        with self.assertRaises(ValueError):
            assemble(self.engine, self.graph, self.chart, self.ids, State(2),
                     extra=(Term(self.chart.frame.task.output),))
        b = Builder(self.graph)
        self.chart.axis.attach(b, self.ids[0], (0.,)*self.chart.axis.width, sources=("bad",))
        with self.assertRaises(ValueError):
            assemble(self.engine, b.freeze(), self.chart, self.ids, State(2))

    def test_two_independently_learned_charts(self):
        results = demo.run()
        self.assertEqual(results["correct"], 48)
        self.assertEqual(results["unaligned"], 0)
        self.assertTrue(results["unchanged"])
        self.assertTrue(results["unrelated"])
        self.assertNotIn("proposal", results["revoked"].values())


class TransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b, cls.c, cls.test = frames(32000, "shear")
        cls.link = Transition.learn(*axes(), cls.a, cls.b, cls.c)

    def test_both_directions(self):
        for v, source, target in ((self.link.versions, self.test.x, self.test.y),
                                    (self.link.versions[::-1], self.test.y, self.test.x)):
            value, loss, err = self.link.transfer(source[0], versions=v)
            self.assertLess(np.linalg.norm(np.array(value)-target[0]), .01)
            self.assertLess(max(loss, err), .04)
        with self.assertRaises(Unresolved):
            self.link.transfer(self.test.x[0], versions=("old", "new"))
        with self.assertRaises(Unresolved):
            self.link.transfer((12., 3.), versions=self.link.versions)
        with self.assertRaises(ValueError):
            replace(self.link, tolerance=100.)

    def test_fold_rejected(self):
        a, b, c, _ = frames(32001, "fold")
        with self.assertRaises(Unresolved):
            Transition.learn(*axes(), a, b, c)
        with self.assertRaises(Unresolved):
            Transition.learn(*axes(), replace(a, y=(a.y[1], *a.y[1:])), b, c)

    def test_independent_anchors(self):
        with self.assertRaises(ValueError):
            Transition.learn(*axes(), self.a, self.b, replace(self.c, groups=self.a.groups))
        with self.assertRaises(Unresolved):
            self.link.transfer(self.test.x[0], versions=self.link.versions, withdrawn=self.a.groups)

    def test_new_probes(self):
        plan = request(self.link, self.test.ids, self.test.x, Source("live"))
        target = np.asarray([self.test.y[i] for i in plan.indices])
        permit = plan.confirm(target)
        self.assertLess(max(permit.errors), .04)
        with self.assertRaises(Unresolved):
            permit.transfer(self.test.x[0], versions=self.link.versions, withdrawn=("live",))
        with self.assertRaises(Unresolved):
            plan.confirm(target+.2)
        with self.assertRaises(ValueError):
            plan.confirm(target[1:])

    def test_probe_replay_and_lineage(self):
        with self.assertRaises(Unresolved):
            request(self.link, self.test.ids, self.test.x, Source("copy", self.b.groups))
        with self.assertRaises(ValueError):
            request(self.link, self.test.ids, self.a.x[:len(self.test.ids)], Source("live"))
        with self.assertRaises(ValueError):
            request(self.link, self.test.ids, self.test.x, Source("live"), count=0)
