"""Contract, leakage, structural and decision regressions for Ultimate 02."""
from dataclasses import replace
from itertools import product
import unittest
import numpy as np
from experiments.u02.worlds import synthetic, external
from experiments.u02.diagnosis import chess, instruments, measure
from hkb import (View, SemanticModel, Inquiry, Probe, GuardedInquiry,
                 continue_path, recommend)
from hkb.geometry import anchor
from hkb.review import Diagnosis
from hkb.semantic import margins


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = synthetic(1000, 2713)
        cls.world = data.world
        cls.view = data.view
        cls.fit = cls.view.extract(data.world, data.train, training=True)
        cls.panel = cls.view.extract(data.world, data.test)
        cls.cal = cls.view.extract(data.world, data.cal)
        cls.model = SemanticModel(cls.fit)
        cls.c = cls.model.calibrate(cls.cal, data.cal_labels)
        cls.task = data

    def test_feature_leak(self):
        for inputs in ((("link",),), (("sensor", "link"),)):
            with self.assertRaises(ValueError):
                View("link", inputs, self.view.outputs)
        with self.assertRaises(ValueError):
            View("link", self.view.inputs, (("link",),))

    def test_hidden_and_observed_are_distinct(self):
        with self.assertRaises(ValueError):
            self.view.extract(self.world, self.task.train)
        with self.assertRaises(ValueError):
            self.view.extract(self.world, self.task.test, training=True)
        with self.assertRaises(ValueError):
            self.model.scores(self.fit)
        with self.assertRaises(ValueError):
            self.model.propose(self.cal, self.c)

    def test_snapshot_retraction(self):
        old = self.world
        updated = old.revise(retract=[self.panel.evidence[0][0]])
        with self.assertRaises(ValueError):
            self.model.scores(self.view.extract(updated, self.task.test))
        p = self.model.propose(self.panel, self.c)[0]
        with self.assertRaises(ValueError):
            continue_path(updated, p, ("zone",))

    def test_calibrator_binding(self):
        other = SemanticModel(self.fit, method="linear")
        with self.assertRaises(ValueError):
            other.propose(self.panel, self.c)
        hidden = self.view.extract(self.world, self.task.train, training=True,
                                   hide=[(1,)]*len(self.task.train))
        self.assertNotEqual(SemanticModel(hidden).key, self.model.key)

    def test_no_self_support(self):
        old = self.world.version
        for p in self.model.propose(self.panel, self.c):
            self.assertEqual(p.origin, "inferred")
            self.assertFalse(self.world.lookup(p.scope,p.subject,p.relation))
            self.assertTrue(all(self.world.records[k].role != "link" for k in p.evidence))
            with self.assertRaises(ValueError):
                continue_path(self.world,p,("link",))
        self.assertEqual(self.world.version, old)

    def test_anchors_and_masking(self):
        who = self.panel.queries[0].subject
        before = anchor(who,128)
        data = self.view.extract(self.world,self.task.test,hide=[(0,)]*len(self.task.test))
        self.assertEqual(data.records[0][0],None)
        self.assertNotIn(who+".x0",data.evidence[0])
        self.assertIn(who+".x0",self.panel.evidence[0])
        self.assertFalse(np.array_equal(self.model.scores(self.panel),self.model.scores(data)))
        np.testing.assert_array_equal(before,anchor(who,128))

    def test_unseen_endpoints(self):
        sets = [{v for row in panel.targets for v in row}
                for panel in [self.fit,self.cal,self.panel]]
        self.assertFalse(sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2])
        self.assertFalse(self.panel.labels)

    def test_renaming_does_not_change_scores(self):
        new = tuple(replace(q, subject="unseen"+str(i))
                    for i,q in enumerate(self.panel.queries))
        np.testing.assert_array_equal(self.model.scores(self.panel),
                                      self.model.scores(replace(self.panel,queries=new)))

    def test_candidate_reordering(self):
        rev = [replace(q,candidates=q.candidates[::-1]) for q in self.task.test]
        other = self.view.extract(self.world,rev)
        np.testing.assert_allclose(self.model.scores(self.panel)[:,::-1],
                                   self.model.scores(other),atol=1e-12)

    def test_indistinguishable_objects(self):
        q = self.task.test[0]
        # Give all ten objects the exact same profile as the top object.
        best = self.model.scores(self.panel)[0].argmax()
        source = q.candidates[best]
        replacement = []
        for obj in q.candidates:
            for path in self.view.outputs:
                a, = self.world.lookup(q.scope,source,path[0])
                b, = self.world.lookup(q.scope,obj,path[0])
                replacement.append(replace(b,obj=a.obj))
        new = self.world.revise(retract=[f.key for f in replacement],add=replacement)
        fit = self.view.extract(new,self.task.train,training=True)
        model = SemanticModel(fit)
        c = model.calibrate(self.view.extract(new,self.task.cal),self.task.cal_labels)
        panel = self.view.extract(new,[q])
        scores = model.scores(panel)
        self.assertTrue(np.all(scores==scores[0,0]))
        prediction, = model.propose(panel,c)
        self.assertIn(len(prediction.choices),(0,10))

    def test_ambiguity_follows_all_branches(self):
        p = self.model.propose(self.panel,self.c)[0]
        objects = self.task.test[0].candidates
        p = replace(p,choices=objects,status="ambiguous")
        zones = {self.world.lookup(p.scope,k,"zone")[0].obj for k in objects}
        self.assertEqual(set(continue_path(self.world,p,("zone",))),zones)

    def test_no_support(self):
        p = self.view.extract(self.world,self.task.test[:1],hide=[range(10)])
        result, = self.model.propose(p,self.c)
        self.assertEqual(result.status,"no_support")
        self.assertFalse(continue_path(self.world,result,("zone",)))

    def test_margin_tie_and_negative(self):
        np.testing.assert_allclose(margins(np.array([[3.,2.,1.],[2.,2.,0.]])),
                                   [[-1.,1.,2.],[0.,0.,2.]])
        with self.assertRaises(ValueError):
            margins(np.array([[1.,np.nan]]))

    def test_calibration_too_short(self):
        short = self.view.extract(self.world,self.task.cal[:1])
        c = self.model.calibrate(short,self.task.cal_labels[:1])
        self.assertTrue(np.isinf(c.threshold))
        for p in self.model.propose(self.panel,c):
            self.assertEqual(len(p.choices),10)

    def test_questions_only_for_missing_data(self):
        with self.assertRaises(ValueError):
            recommend(self.model,self.panel,[(1,)]*len(self.panel.records))
        p = self.view.extract(self.world,self.task.test[:1],hide=[(3,4)])
        r, = recommend(self.model,p,[(3,4)])
        self.assertIn(r.path,[self.view.inputs[3],self.view.inputs[4]])
        self.assertGreater(r.gain_bits,0)
        empty, = recommend(self.model,p,[()])
        self.assertEqual(empty.status,"no_gain")

    def test_training_requires_labels_and_bijective_shuffle(self):
        with self.assertRaises(ValueError):
            SemanticModel(self.panel)
        with self.assertRaises(ValueError):
            SemanticModel(self.fit,permutation=[0]*len(self.fit.labels))

    def test_class_guards(self):
        data = external("85A",0)
        train = data.view.extract(data.world,data.train,training=True)
        cal = data.view.extract(data.world,data.cal)
        test = data.view.extract(data.world,data.test)
        model = SemanticModel(train, "balanced")
        plain = model.calibrate(cal,data.cal_labels)
        guard = model.calibrate(cal,data.cal_labels,protect_classes=True)
        self.assertNotEqual(plain.key,guard.key)
        for key, threshold in guard.per_class:
            self.assertGreaterEqual(threshold, plain.threshold)
            if data.cal_labels.count(key)<9:
                self.assertTrue(np.isinf(threshold))
        for p,w in zip(model.propose(test,plain),model.propose(test,guard)):
            self.assertTrue(set(p.choices)<=set(w.choices))

    def test_no_class_balancing_unknown_objects(self):
        with self.assertRaises(ValueError):
            SemanticModel(self.fit,"balanced")
        with self.assertRaises(ValueError):
            self.model.calibrate(self.cal,self.task.cal_labels,protect_classes=True)

    def test_wals_holdout(self):
        data = external("85A",1)
        for group,other in product(range(3),repeat=2):
            if group!=other:
                self.assertFalse(set(data.groups[group]) & set(data.groups[other]))
        excluded = {"81A","82A","84A","85A","95A","96A","97A"}
        self.assertFalse({p[0] for p in data.view.inputs} & excluded)
        self.assertTrue(all(not data.world.lookup(q.scope,q.subject,"85A")
                            for q in data.cal+data.test))


class Decisions(unittest.TestCase):
    def setUp(self):
        self.d = Diagnosis((("a",),("b",)),None,1,False,1)
        self.a = Probe("a","First reading?","lab",1,(.95,.05))
        self.b = Probe("b","Second reading?","lab",1,(.95,.05))

    def test_exact_value(self):
        p = Inquiry(self.d,[self.a],1)
        self.assertAlmostEqual(p.next().loss,.05)
        self.assertEqual(p.next([("a",True)]).hypothesis, ("a",))
        self.assertEqual(p.next([("a",False)]).hypothesis, ("b",))
        self.assertAlmostEqual(p.next().loss, measure(p,"optimal")["loss"])

    def test_inseparable(self):
        p = Inquiry(self.d,[replace(self.a,likelihood=(.7,.7))],2)
        self.assertIsNone(p.next().question)
        self.assertIsNone(p.next().hypothesis)
        self.assertAlmostEqual(p.next().loss,.2)

    def test_repeated_supplier(self):
        p = Inquiry(self.d,[self.a,self.b],2)
        self.assertIsNone(p.next([("a",True)]).question)
        with self.assertRaises(ValueError):
            p.next([("a",True),("b",True)])

    def test_impossible(self):
        p = Inquiry(self.d,[replace(self.a,likelihood=(0,0))],1)
        with self.assertRaises(ValueError):
            p.next([("a",True)])

    def test_over_budget(self):
        p = Inquiry(self.d,[self.a],0)
        self.assertIsNone(p.next().question)
        with self.assertRaises(ValueError):
            p.next([("a",False)])
        with self.assertRaises(ValueError):
            Inquiry(replace(self.d,truncated=True),[self.a],1)

    def test_quality_guard(self):
        strong = Inquiry(self.d,[self.a],1)
        untrusted = Inquiry(self.d,[replace(self.a,likelihood=(.5,.5))],1)
        decision = GuardedInquiry([strong,untrusted]).next()
        self.assertIsNone(decision.question)
        self.assertAlmostEqual(decision.loss_bound,.2)
        with self.assertRaises(ValueError):
            GuardedInquiry([strong,Inquiry(self.d,[self.a],2)])

    def test_optimal_policy(self):
        d = chess()
        p = Inquiry(d,instruments(d),4)
        self.assertLess(p.next().loss,p.next(strategy="greedy").loss)
        key = p.next().question.key
        self.assertNotEqual(p.next([(key,True)]).question.key,
                            p.next([(key,False)]).question.key)

    def test_correlated_ambiguity(self):
        p = Inquiry(self.d,[self.a,self.b],2)
        self.assertAlmostEqual(p.next().loss,.05)
        self.assertAlmostEqual(GuardedInquiry([p]).next().loss_bound,p.next().loss)

    def test_hypothesis_alignment(self):
        with self.assertRaises(ValueError):
            Inquiry(self.d,[replace(self.b,likelihood=(.5,))],1)
        with self.assertRaises(ValueError):
            Inquiry(self.d,[self.a],1,prior=[0,1])
        with self.assertRaises(ValueError):
            replace(self.a,likelihood=(.2,float("nan")))


if __name__ == "__main__":
    unittest.main()
