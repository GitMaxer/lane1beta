from dataclasses import replace
import unittest
import numpy as np
from experiments.u03.growth import synthetic, build
from experiments.u03.prepare import extract
from hkb import (ActiveSearch, UncertainSearch, Audit, ExceptionBank, Extension, LocalAtlas,
                 ContextReader,
                 PairGuard, Map)
from hkb.bridges import Balance
from hkb.geometry import anchor


class LocalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = synthetic(3119)
        cls.d = d
        cls.test = d.destinations["C"][1]
        cls.atlas = LocalAtlas(d.world, d.train, ("exception",))
        cls.reading = cls.atlas.read(cls.test)

    def test_exact_witness_and_retraction(self):
        bank = self.atlas.bank
        self.assertEqual(len(bank.entries), sum(self.d.train.labels))
        row = bank.entries[0]
        self.assertEqual(row.sources, ("A",))
        self.assertEqual(len(row.inputs), 9)
        changed = self.d.world.revise(retract=row.evidence)
        with self.assertRaises(ValueError):
            bank.resolve(changed)
        restored = changed.revise(add=bank.resolve(self.d.world)[0])
        self.assertEqual(bank.resolve(restored), bank.resolve(self.d.world))
        np.testing.assert_array_equal(anchor(row.subject, 64), anchor(restored.records[row.evidence[0]].subject, 64))

    def test_duplicate_witness_conserves_evidence_not_votes(self):
        row = self.atlas.bank.entries[0]
        copy = replace(self.d.world.records[row.evidence[0]], key="extra")
        extended = self.d.world.revise(add=[copy])
        panel = self.d.train.view.extract(extended, self.d.train.queries, training=True)
        other = ExceptionBank.capture(extended, panel, {"exception"})
        self.assertEqual(len(other.entries), len(self.atlas.bank.entries))
        self.assertEqual(len(other.entries[0].evidence), 2)
        self.assertEqual(other.entries[0].sources, ("A",))
        conflict = extended.revise(add=[replace(copy, key="opposite", obj="ordinary")])
        with self.assertRaises(ValueError):
            panel.view.extract(conflict, panel.queries, training=True)

    def test_unsupported(self):
        t = self.test
        masked = t.view.extract(self.d.world, t.queries[:2], hide=[range(9)]*2)
        reading = self.atlas.read(masked)
        self.assertEqual(reading.alternatives(0), ())
        self.assertIsNone(ActiveSearch(reading, 1).ask())

    def test_order_and_snapshot(self):
        t = self.test
        for bad in (self.d.train, replace(t, version="outdated"),
                    replace(t, queries=tuple(replace(q, candidates=q.candidates[::-1])
                                             for q in t.queries))):
            with self.assertRaises(ValueError):
                self.atlas.read(bad)
        with self.assertRaises(ValueError):
            ExceptionBank.capture(self.d.world, replace(self.d.train, evidence=()), ("exception",))
        with self.assertRaises(ValueError):
            LocalAtlas(self.d.world, self.d.train, ("ordinary", "exception"))

    def test_neighborhoods_and_training_order(self):
        train = self.d.train
        rev = train.view.extract(self.d.world, train.queries[::-1], training=True)
        other = LocalAtlas(self.d.world, rev, {"exception"}).read(self.test)
        np.testing.assert_allclose(other.mixed, self.reading.mixed, atol=1e-10)
        np.testing.assert_allclose(other.mixed.sum(1), 1.)
        self.assertTrue(all(b >= n >= 1 and r <= 1 for b, n, r in other.support))
        with self.assertRaises(ValueError):
            other.mixed[0, 0] = 3

    def test_budget_and_pending(self):
        for kind in (ActiveSearch, UncertainSearch):
            self.assertIsNone(kind(self.reading, 0).ask())
            search = kind(self.reading, 2)
            q = search.ask()
            self.assertEqual(q, search.ask())
            for wrong, answer in ((q, "other"), (replace(q, step=1), "ordinary")):
                with self.assertRaises(ValueError):
                    search.observe(self.d.world, wrong, answer)
            with self.assertRaises(ValueError):
                search.observe(self.d.world.revise(retract=["A.dev.0.out"]), q, "ordinary")
            search.observe(self.d.world, q, "ordinary")
            self.assertNotEqual(q.question, search.ask().question)
            with self.assertRaises(ValueError):
                search.observe(self.d.world, q, "exception")
            search.observe(self.d.world, search.ask(), "exception")
            self.assertIsNone(search.ask())
            self.assertEqual(len(search.history), 2)

    def test_calibration_overlap(self):
        r = self.reading
        labels = [r.panel.view.classes[i] for i in self.d.truth["C"]]
        guard = PairGuard.fit(r, labels)
        with self.assertRaises(ValueError):
            guard.apply(r)
        self.assertLessEqual(guard.losses, int(.04*guard.common))

    def test_three_class_guard_ties_and_budget(self):
        from experiments.u02.worlds import external
        d = external("83A", 0)
        atlas = LocalAtlas(d.world, d.view.extract(d.world, d.train, training=True),
                           d.view.classes[2:])
        cal = atlas.read(d.view.extract(d.world, d.cal))
        test = atlas.read(d.view.extract(d.world, d.test))
        guard = PairGuard.fit(cal, d.cal_labels, limit=0)
        self.assertEqual(guard.losses, 0)
        pairs = guard.apply(test)
        for i, pair in enumerate(pairs):
            self.assertEqual(len(set(pair)), 2)
            self.assertEqual(pair[0], test.alternatives(i)[0])
        with self.assertRaises(ValueError):
            guard.apply(replace(test, model="other"))

    def test_disagreement_is_distinct_from_rare(self):
        pred = ["exception"]*len(self.d.train.labels)
        bank = ExceptionBank.capture(self.d.world, self.d.train, predictions=pred)
        self.assertTrue(bank.entries)
        self.assertTrue(all(e.predicted == "exception" and e.value == "ordinary"
                            for e in bank.entries))


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = synthetic(3163)
        cls.model = Extension(d.world, d.train, d.core)
        cls.dev, cls.test = d.destinations["C"]
        cls.gate = cls.model.validate(d.world, d.witness, cls.dev)
        cls.d = d

    def test_discovery_growth_and_unchanged_core(self):
        m, axis = self.model, self.model.axis
        self.assertEqual(tuple(j for j, _ in axis.term), (1, 4, 7))
        design = m._design(self.d.train)
        e = axis.residual(self.d.train.records, design)
        np.testing.assert_allclose(design.T @ e, 0, atol=1e-9)
        self.assertEqual(np.linalg.matrix_rank(np.column_stack((design, e))), axis.rank+1)
        np.testing.assert_array_equal(design[:, 1:], m.base.x)
        self.assertEqual(len(m.exceptions.entries), axis.balance.fixed)
        self.assertTrue(self.gate.passed)
        np.testing.assert_array_equal(m.predict(self.test, self.gate), self.d.truth["C"])
        self.assertTrue((m.ablation(self.test, self.gate, "projected") != self.d.truth["C"]).any())

    def test_condition_already_spanned(self):
        rows = [((str(i % 2), str(i % 2)), i % 2) for i in range(40)]
        data = {(k, "dev"): rows for k in "ABC"}
        data["C", "test"] = rows
        d = build(("a", "b"), 1, ("no", "yes"), data, "A", "B", ("C",), "target")
        self.assertIsNone(Extension(d.world, d.train, 1).axis)

    def test_origin_integrity(self):
        d = self.d
        with self.assertRaises(ValueError):
            self.model.validate(d.world, d.witness, d.witness)
        with self.assertRaises(ValueError):
            self.model.validate(d.world, replace(d.witness, labels=d.witness.labels[::-1]), self.dev)
        w = Map(d.world.entities, d.world.roles, tuple(
            replace(f, source="A") if f.scope == "B" else f for f in d.world.facts))
        view = d.train.view
        train, witness, local = (view.extract(w, p.queries, training=True)
                                 for p in (d.train, d.witness, self.dev))
        with self.assertRaises(ValueError):
            Extension(w, train, d.core).validate(w, witness, local)

    def test_no_application_outside_gate(self):
        m = self.model
        for t in (self.dev, replace(self.test, version="stale"),
                  replace(self.test, queries=tuple(replace(q, scope="A") for q in self.test.queries)),
                  replace(self.test, queries=self.dev.queries)):
            with self.assertRaises(ValueError):
                m.predict(t, self.gate)
        with self.assertRaises(ValueError):
            m.predict(self.test, replace(self.gate, local=Balance(8, 8, 0)))

    def test_explanation_and_blind_shift(self):
        d = synthetic(3119, "shift")
        dev, panel = d.destinations["C"]
        m = Extension(d.world, d.train, d.core)
        gate = m.validate(d.world, d.witness, dev)
        self.assertTrue(gate.replication.passed)
        self.assertFalse(gate.local.passed)
        pred = m.predict(panel, gate)
        idx = np.flatnonzero(pred != m.ablation(panel, gate, "extended"))[0]
        detail = m.explain(panel, gate, idx)
        self.assertEqual(detail["base"], detail["decision"])
        self.assertNotEqual(detail["candidate"], detail["decision"])
        self.assertEqual(detail["origin"], "inferred")
        self.assertTrue(all(d.world.records[k].role != "response" for k in detail["evidence"]))
        self.assertEqual(d.world.lookup("C", detail["subject"], "response"), ())

    def test_bad_source_noise_and_drift(self):
        for case in ("bad_source", "noise", "permuted"):
            d = synthetic(3163, case)
            dev, panel = d.destinations["C"]
            m = Extension(d.world, d.train, d.core)
            gate = m.validate(d.world, d.witness, dev)
            self.assertEqual(gate.passed, case == "permuted")
            audit = Audit(m, panel, gate, 0)
            if case == "permuted":
                with self.assertRaises(ValueError):
                    audit.finish()
                with self.assertRaises(ValueError):
                    audit.observe(d.world, panel.queries[(audit.indices[0]+1)%200], "ordinary")
            for i in audit.indices:
                q = audit.ask()
                audit.observe(d.world, q, q.candidates[d.truth["C"][i]])
            stat, keep, pred = audit.finish()
            self.assertFalse(stat.passed)
            self.assertEqual(keep.sum(), 200-len(audit.indices))
            np.testing.assert_array_equal(pred, m.ablation(panel, gate, "base")[keep])

    def test_threshold(self):
        self.assertFalse(Balance(7, 7, 0).passed)
        self.assertFalse(Balance(20, 12, 8).passed)
        self.assertTrue(Balance(20, 13, 7).passed)

    def test_same_gate_for_full_coordinates(self):
        full = ContextReader(self.d.world, self.d.train, self.d.core, method="uniform")
        gate = full.validate(self.d.world, self.d.witness, self.dev)
        self.assertTrue(gate.passed)
        np.testing.assert_array_equal(full.predict(self.test, gate), self.d.truth["C"])
        with self.assertRaises(ValueError):
            full.predict(self.test, self.gate)
        with self.assertRaises(ValueError):
            full.ablation(self.test, gate, "projected")
        with self.assertRaises(ValueError):
            full.predict(self.dev, gate)

    def test_parser(self):
        obj = ["2", "_", "_", "PRON", "_", "PronType=Prs", "10", "obj"]
        verb = ["10", "_", "_", "VERB", "_", "_", "0", "root"]
        self.assertEqual(extract([obj, verb])[-1], "OV")
        self.assertIsNone(extract([verb]))
