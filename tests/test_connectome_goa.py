from dataclasses import replace
import math
import unittest

import numpy as np
from hkb.core import Fact, Role, Law, Map
from hkb.registry import LawRecord
from hkb.connectome import Builder, Connectome, entity
from hkb.coordinates import Axis
from hkb.witness import Source, Unresolved
from goa.atlas import Interpreter, Term, Question, State, LocalCache, distance
from goa.consequences import induce
from goa.transport import Bridge, Anchors
from goa.topology import discover, displacement
from goa.discovery import investigate, interpret, challenge
from goa.monitor import Reading, Watch
from experiments.g import snapshot, drum, native, search, habitat


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.b = Builder()
        world = Map({"x": "article", "a": "material", "b": "material"},
                    (Role("composition", "article", "material"),
                     Role("substance", "article", "material")),
                    tuple(Fact(str(i), "ctx", "x", "composition", value, f"source{i}")
                          for i, value in enumerate("ab")))
        self.law = LawRecord.path(Law("l", ("composition",), "substance"))
        self.ids = self.b.ingest(world, "w", [self.law])
        self.x, self.a, self.b_id = [entity("w", k) for k in ("x", "a", "b")]
        self.role = entity("role/w", "composition")
        self.graph = self.b.freeze()

    def test_namespace_and_alias(self):
        other = self.b.register("new", "a", "material")
        self.b.alias("en", "a", self.a, "a1")
        self.b.alias("en", "a", other, "a2")
        g = self.b.freeze()
        self.assertNotEqual(other, self.a)
        self.assertIsNone(g.resolve("en", "a"))
        self.assertEqual(g.without("a2").resolve("en", "a"), self.a)
        self.assertIsNone(self.graph.resolve("en", "a"))
        np.testing.assert_array_equal(g.address(self.a), self.graph.address(self.a))
        with self.assertRaises(ValueError):
            self.b.register("w", "a", "different")

    def test_conflict_blocks_search(self):
        engine = Interpreter()
        args = ("ctx", self.x, self.role)
        self.assertEqual(engine.answer(self.graph, *args, search=())[0], "conflict")
        status, rows = engine.answer(self.graph.without("source0"), *args)
        self.assertEqual((status, rows), ("observed", ((self.b_id, self.ids["1"]),)))
        with self.assertRaises(ValueError):
            engine.answer(self.graph, "ctx", self.a, self.role)

    def test_scope_and_type_gate(self):
        q = Question("composition", "ctx", (Term(search.AXES[0]),))
        for scope, candidates in (("else", [self.a]), ("ctx", [self.x])):
            with self.assertRaises(ValueError):
                Interpreter().answer(self.graph.without("source0", "source1"), scope, self.x,
                                     self.role, search=(q, State(1), candidates))

    def test_reverse_path_and_role(self):
        self.assertEqual(self.graph.path(self.x, self.a), (self.x, self.ids["0"], self.a))
        laws = [k for _, k in self.graph.incident(self.role) if self.graph.rows[k].kind == "law"]
        self.assertEqual(len(laws), 1)
        self.assertEqual(self.graph.path(self.role, laws[0], budget=1), (self.role, laws[0]))
        self.assertEqual(self.graph.path(self.x, self.a, budget=0), ())

    def test_correlated_evidence_withdrawal(self):
        k = self.b.bind("hypothesis", [("reading", self.ids["0"])], "A")
        t = self.b.bind("dependent", [("ancestor", k)], "B")
        old = self.b.freeze()
        new = old.without("source0")
        self.assertTrue(old.active(t))
        self.assertFalse(new.active(t))
        self.assertEqual(len(new.blocked), 3)
        self.assertIs(new.reverse, old.reverse)
        self.assertEqual(Builder(new).freeze().version, new.version)

    def test_checkpoint_roundtrip(self):
        old = self.graph.without("source0")
        clone = Connectome.unpack(old.pack(), expected=old.version)
        self.assertEqual(clone.rows, old.rows)
        self.assertEqual(clone.blocked, old.blocked)
        with self.assertRaises(ValueError):
            Connectome.unpack(old.pack(), expected=self.graph.version)

    def test_immutable_records(self):
        with self.assertRaises(AttributeError):
            self.graph.version = "new"
        with self.assertRaises(TypeError):
            self.graph.rows[self.a] = "new"
        with self.assertRaises(ValueError):
            self.b.bind("observation", [("target", self.a)], "invented")
        with self.assertRaises(ValueError):
            self.b.bind("path", [("end", "absent")], "floating")

    def test_type_part_of_version(self):
        other = Builder()
        other.register("w", "a", "other")
        b = Builder()
        b.register("w", "a", "material")
        self.assertNotEqual(b.freeze().version, other.freeze().version)

    def test_u18_active_authority(self):
        result = habitat.run()
        self.assertTrue(result["exact_parity"] and result["source_blocked"])
        self.assertTrue(result["graph_blocked"])
        self.assertLess(max(result["rms"]), .02)

    def test_u13_trace(self):
        report = snapshot.trace()
        self.assertEqual(report["objections"], report["traced"])
        self.assertEqual(report["children"], 2)
        self.assertEqual(report["available_after_withdrawal"], 0)


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.ids, self.axes = native.panel()
        self.engine = Interpreter()

    def read(self, terms, minimum=1., budget=3, graph=None):
        q = Question("q", "frame", terms, minimum)
        return self.engine.rank(graph or self.graph, q, State(budget), self.ids[0], self.ids[1:])

    def test_arbitrary_geometries(self):
        axis = Axis("phase", "1", "circle", "deg", period=(360.,))
        self.assertEqual(distance(axis, (359,), (1,)), 2.)
        torus = Axis("torus", "1", "torus", "deg", 2, period=(360., 24.))
        self.assertAlmostEqual(distance(torus, (359., 23.), (1., 1.)), math.sqrt(8))
        sphere = Axis("direction", "1", "sphere", "1", 2)
        self.assertAlmostEqual(distance(sphere, (1., 0.), (0., -3.)), math.pi/2)
        ball = Axis("tree", "1", "ball", "1", 2)
        self.assertAlmostEqual(distance(ball, (0., 0.), (.5, 0.)), math.log(3))
        with self.assertRaises(ValueError):
            distance(sphere, (0., 0.), (1., 0.))
        with self.assertRaises(ValueError):
            distance(ball, (1., 0.), (0., 0.))

    def test_invalid_budget_values(self):
        with self.assertRaises(ValueError):
            State(-1)
        with self.assertRaises(ValueError):
            Term(self.axes[0], math.nan)
        with self.assertRaises(ValueError):
            Axis("test", "1", "circle", "deg", period=(-1.,))
        with self.assertRaises(ValueError):
            LocalCache(-1)

    def test_context_switch(self):
        self.assertEqual(self.read((Term(self.axes[0]),)).best, self.ids[1])
        self.assertEqual(self.read((Term(self.axes[2]),)).best, self.ids[2])
        self.assertEqual(self.read((Term(self.axes[0]), Term(self.axes[2]))).status, "ambiguous")

    def test_coverage_not_imputed(self):
        missing = replace(self.axes[1], version="2")
        terms = Term(self.axes[0]), Term(missing)
        self.assertIsNone(self.read(terms).best)
        row = self.read(terms, .5).ranked[0]
        self.assertEqual(row.coverage, .5)
        self.assertIsNone(self.read((terms[0], Term(missing, required=True)), .5).best)

    def test_budget_and_withdrawal(self):
        terms = tuple(Term(a, required=True) for a in self.axes)
        self.assertEqual(self.read(terms, budget=2).status, "unavailable_role")
        first = self.read(terms)
        self.assertIsNotNone(first.best)
        self.assertIsNone(self.read(terms, graph=self.graph.without("fixture")).best)
        self.assertEqual(self.read(terms), first)
        self.assertGreater(self.engine.cache.hits, 0)

    def test_competing_positions(self):
        b = Builder(self.graph)
        axis = self.axes[0]
        axis.attach(b, self.ids[0], (7.,), sources=("external",))
        self.assertIsNone(self.read((Term(axis),), graph=b.freeze()).best)
        self.assertIsNotNone(self.read((Term(axis),), graph=b.freeze().without("external")).best)

    def test_concurrent_contexts(self):
        self.assertEqual(snapshot.isolation(), dict(total=128, isolated=128, distinct_choices=2))

    def test_local_frame_and_revocation(self):
        result = snapshot.projection(210)
        self.assertTrue(result["correct"])
        self.assertEqual(result["revoked"], "unsupported_frame")

    def test_alignment_domain(self):
        def anchors(k):
            x = tuple((float(i+k), 0.) for i in range(-2, 3))
            return Anchors(tuple(str(k)+str(i) for i in range(5)), x,
                           tuple((2.*r+1,) for r, _ in x), (str(k),))
        a, b = anchors(0), anchors(.1)
        with self.assertRaises(ValueError):
            Bridge.fit(("x", "y"), a, a)
        with self.assertRaises(Unresolved):
            Bridge.fit(("x", "y"), a, replace(b, y=b.y[::-1]))
        bridge = Bridge.fit(("x", "y"), a, b)
        for point, versions in (((0., .1), ("x", "y")), ((10., 0.), ("x", "y")),
                                ((0., 0.), ("x", "older"))):
            with self.assertRaises(Unresolved):
                bridge.transfer(point, versions=versions)


class DiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chart = drum.topology(400, (360.,))
        cls.blocks = tuple(drum.make(81, 360., "variable", i) for i in range(4))
        cls.plan = investigate(cls.chart, cls.blocks[0], tolerance=1.)
        cls.approved = cls.plan.verify(cls.blocks[1]).verify(cls.blocks[2])

    def test_short_arc_and_torus(self):
        self.assertEqual(drum.topology(105, (360.,), short=True).geometry, "locally-linear")
        self.assertEqual(drum.topology(107, (270., 350.)).dimension, 2)
        self.assertEqual(drum.topology(110, (360., 360.), coupled=True).dimension, 1)

    def test_unrepeated_seam(self):
        t = drum.tracks(2, (360.,), "t")
        with self.assertRaises(ValueError):
            discover(t, t, step=18.)
        with self.assertRaises(Unresolved):
            discover(t, drum.tracks(3, (360.,), "u", short=True), step=18.)

    def test_signed_lift(self):
        forward = tuple(i % 360 for i in range(0, 361, 30))
        self.assertEqual(displacement(forward, "phase", 360.), 0.)
        self.assertEqual(displacement(forward[::-1], "lift", 360., 31.), -360.)
        self.assertEqual(displacement((355., None, 6.), "lift", 360., 20.), 11.)
        with self.assertRaises(Unresolved):
            displacement((1., 181.), "phase", 360.)
        with self.assertRaises(Unresolved):
            displacement((1., None, 2.), "lift", 360., 95.)

    def test_lineage_and_duplicate_cases(self):
        a, b, _, _ = self.blocks
        with self.assertRaises(ValueError):
            self.plan.verify(replace(b, source=Source("copy", (a.source.name,))))
        with self.assertRaises(ValueError):
            self.plan.verify(replace(a, source=b.source))
        with self.assertRaises(ValueError):
            self.plan.verify(replace(b, cases=(b.cases[1], *b.cases[1:])))

    def test_unqualified_transfer(self):
        self.assertTrue(self.approved.admitted)
        with self.assertRaises(Unresolved):
            self.plan.issue(self.blocks[3].cases)
        with self.assertRaises(Unresolved):
            self.approved.issue(self.blocks[3].cases, [self.blocks[0].source.name])
        with self.assertRaises(ValueError):
            self.approved.verify(self.blocks[3])

    def test_freeze_and_credit(self):
        test = self.blocks[3]
        f = self.approved.issue(test.cases)
        counts = self.approved.credit(self.blocks[0], test, f)
        self.assertEqual(counts["total"], counts["union"])
        with self.assertRaises(ValueError):
            self.approved.credit(self.blocks[0], test, replace(f, predictions=(0.,)*len(test.cases)))
        with self.assertRaises(ValueError):
            f.errors(replace(test, cases=test.cases[::-1]))

    def test_challenge_is_one_shot(self):
        panel = self.blocks[-1]
        probe = challenge(self.approved, panel.cases, panel.source)
        with self.assertRaises(Unresolved):
            probe.restrict(probe.predicted+3.)
        ok = probe.restrict(probe.predicted)
        with self.assertRaises(Unresolved):
            challenge(ok, panel.cases, Source("new"))
        with self.assertRaises(Unresolved):
            ok.issue(panel.cases, withdrawn=(panel.source.name,))

    def test_disputed_laws_do_not_vote(self):
        b = Builder()
        key = b.register("lab", "x", "domain")
        self.plan.record(b, key)
        def read():
            return interpret(b.freeze(), key, self.blocks[3].cases[0], State(3))
        self.assertEqual(read().status, "missing")
        self.approved.record(b, key)
        self.assertEqual(read().status, "prediction")
        probe = challenge(self.approved, self.blocks[-1].cases, self.blocks[-1].source)
        probe.restrict(probe.predicted).record(b, key)
        self.assertEqual(read().status, "ambiguous")

    def test_same_snapshot(self):
        rows = snapshot.drums()
        self.assertEqual(len(set(row["snapshot"] for row in rows)), 1)
        self.assertEqual(rows[3]["status"], "missing_history")

    def test_sensor_fault(self):
        result = drum.trial(24005, "fault")
        self.assertFalse(result["approved"])
        self.assertEqual(result["union"], 0)

    def test_audit_cannot_train(self):
        train = search.calibration(50, "turn", "fit")
        with self.assertRaises(ValueError):
            induce("turn", "lab", search.AXES, train, train)
        control = search.calibration(51, "turn", "check")
        model = induce("turn", "lab", search.AXES, train, control, tolerance=.4)
        with self.assertRaises(Unresolved):
            model.apply(train[0].subjects)
        with self.assertRaises(Unresolved):
            model.apply([], ("turn/fit",))

    def test_nontransfer_substitution(self):
        self.assertEqual(sorted(ok for _, ok in search.functional()), [False, True])

    def test_watch_suspend_and_log(self):
        case = self.blocks[-1].cases[0]
        v, pending = Watch(self.approved, 1).step(case)
        with self.assertRaises(Unresolved):
            pending.step(self.blocks[-1].cases[1])
        suspended = pending.measure(Reading(Source("sensor"), v+20))
        with self.assertRaises(ValueError):
            suspended.repeat(Reading(Source("sibling", ("sensor",)), v))
        dispute = suspended.repeat(Reading(Source("meter"), v))
        self.assertEqual(dispute.status, "instrument_disagreement")
        with self.assertRaises(Unresolved):
            dispute.step(self.blocks[-1].cases[1])
        b = Builder()
        domain = b.register("world", "x", "domain")
        handle = self.approved.record(b, domain)
        collision = dispute.record(b, handle)
        graph = b.freeze()
        self.assertEqual(len(tuple(graph.incident(collision, "observed"))), 2)
        self.assertTrue(graph.without("meter").active(handle))
        self.assertFalse(graph.without("meter").active(collision))

    def test_watch_independence(self):
        case = self.blocks[-1].cases[0]
        v, w = Watch(self.approved, 1).step(case)
        with self.assertRaises(ValueError):
            w.measure(Reading(self.blocks[0].source, v))
        good = w.measure(Reading(Source("fresh"), v))
        with self.assertRaises(ValueError):
            good.step(case)
        with self.assertRaises(Unresolved):
            good.step(self.blocks[-1].cases[1], withdrawn=("fresh",))
        dispute = w.measure(Reading(Source("fresh"), v+3))
        same = dispute.repeat(Reading(Source("second"), v+3.1))
        self.assertEqual(same.status, "replicated_residual")
