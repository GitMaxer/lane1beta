"""Contract tests; no dummy organism or memory-write claims."""
import unittest
import json
import numpy as np
from experiments.knowledge_core_unification.hmce.schema import LABELS
from experiments.knowledge_core_unification.hmce.vsa2_projector.projector import (
    Annotation, Example, Projector, Proposal, Policy, SCHEMA_SHA, simplex, _group_risk)
from experiments.knowledge_core_unification.hmce.vsa2_projector.bridge import router_sidecar
from experiments.knowledge_core_unification.hmce.vsa2_projector.benchmark import fixture, select, VIEWS
from experiments.knowledge_core_unification.hmce.vsa2_projector.contextual import sequence_views, STOCK, ROLES, TRANSITIONS


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(42)
        cls.rows=[]
        # Train one axis with 3 vertices, equal-signed mixed and explicitly
        # withheld observations. Another category is entirely unsurveyed.
        for split,n in enumerate((100,55,55)):
            rr=[]
            for i in range(n):
                weights=[(1,0,0),(0,1,0),(0,0,1),(.5,0,.5),None][i%5]
                lev=int(rng.integers(0,64))
                x=np.zeros(64)
                x[:4]=(0,0,0,0) if weights is None else (*weights,1+lev/63)
                x[:4]+=rng.normal(0,.001,4)
                rr.append(Example(f"{split}-{i}",f"{split}-{i}",{"view":x},
                         {"metaphor":Annotation(weights,lev if weights is not None else None)}))
            cls.rows.append(rr)
        cls.model=Projector(("view",),Policy(ridge=.01)).fit(*cls.rows[:2])

    def test_inventory(self):
        self.assertEqual(len(LABELS),64)
        self.assertEqual(len(set(LABELS)),64)
        self.assertRaises(ValueError, Example,"id","g",{"x":np.zeros(64)},{"topology.lacuna":Annotation(None)})

    def test_triads(self):
        v=simplex(np.array([[-3,1,2],[0.5,0,0.5],[0,1,0]]))
        np.testing.assert_allclose(v.sum(1),1)
        np.testing.assert_allclose(v[1],(.5,0,.5))
        np.testing.assert_allclose(v[2],(0,1,0))
        self.assertRaises(ValueError,Annotation,(-1,1,1))
        self.assertRaises(ValueError,Annotation,None,0)
        self.assertRaises(ValueError,Annotation,(0,1,0),True)

    def test_mask_and_calibration(self):
        known=[r for r in self.rows[2] if r.annotations["metaphor"].occupancy is not None]
        out=[self.model.predict(r.views) for r in known]
        self.assertGreater(sum("metaphor" in p.weights() for p in out),30)
        self.assertTrue(all(set(p.weights())<={"metaphor"} for p in out))
        self.assertTrue(all(p.schema_sha==SCHEMA_SHA for p in out))
        self.assertTrue(all(not p.known[LABELS.index("axiom")] for p in out))

    def test_unknown_not_neutral(self):
        unknown=[r for r in self.rows[2] if r.annotations["metaphor"].occupancy is None]
        self.assertEqual(sum(sum(self.model.predict(r.views).known) for r in unknown),0)
        for i in (1,3):
            r=self.rows[2][i]
            p=self.model.predict(r.views)
            self.assertTrue(p.known[LABELS.index("metaphor")])
        p,q=[self.model.predict(self.rows[2][i].views) for i in (1,3)]
        self.assertGreater(p.weights()["metaphor"][1],.8)
        self.assertLess(q.weights()["metaphor"][1],.2)

    def test_missing_and_ood(self):
        for v in ({},{"other":np.zeros(64)},{"view":np.full(64,np.nan)}):
            with self.assertRaises(ValueError): self.model.predict(v)
        p=self.model.predict({"view":np.full(64,1000.)})
        self.assertFalse(any(p.known))
        self.assertTrue(all(v is None for v in p.occupancy))

    def test_split_integrity(self):
        tr,ca=self.rows[:2]
        with self.assertRaises(ValueError): Projector(("view",)).fit(tr,tr)
        r=ca[0]
        with self.assertRaises(ValueError):
            Projector(("view",)).fit(tr,[Example(r.identity,tr[0].group,dict(r.views),dict(r.annotations)),*ca[1:]])
        with self.assertRaises(ValueError):
            Projector(("view",)).fit(tr,[Example(r.identity,r.group,dict(tr[0].views),dict(r.annotations)),*ca[1:]])

    def test_missing_review_does_not_train_withhold(self):
        tr,ca=self.rows[:2]
        tr=[Example(r.identity,r.group,dict(r.views),{} if r.annotations["metaphor"].occupancy is None else dict(r.annotations)) for r in tr]
        m=Projector(("view",)).fit(tr,ca)
        self.assertEqual(m.audit["metaphor"]["fit_withheld_groups"],0)
        self.assertFalse(any(m.predict(ca[0].views).known))

    def test_group_risk_is_not_row_count(self):
        n,risk=_group_risk(["a","a","b"],[True,True,True],[False,True,False])
        self.assertEqual((n,risk),(2,.5))

    def test_group_weighting_duplicate(self):
        tr,ca=self.rows[:2]
        r=tr[1]
        # Cloning an independent group must not increase its fit influence.
        m=Projector(("view",),Policy(ridge=.01)).fit([*tr,Example("clone",r.group,dict(r.views),dict(r.annotations))],ca)
        x=self.rows[2][3].views
        np.testing.assert_allclose(m.raw_diagnostics(x)["metaphor"],self.model.raw_diagnostics(x)["metaphor"],atol=1e-10)

    def test_sidecar_no_authority(self):
        p=self.model.predict(self.rows[2][1].views)
        d=router_sidecar(p)
        self.assertEqual(d["authority"],"candidate_only")
        self.assertEqual(len(d["known"]),64)
        self.assertNotIn("identity",d)
        self.assertEqual(d["micro"],{k:list(v) for k,v in p.weights().items()})
        self.assertEqual(set(d["level_predictions"])<=set(d["micro"]),True)

    def test_real_microfield_roundtrip(self):
        p=self.model.predict(self.rows[2][3].views)
        field=p.to_microfield()
        np.testing.assert_allclose(field.weights("metaphor"),p.weights()["metaphor"],atol=1e-10)
        self.assertEqual(sum(field.known),sum(p.known))

    def test_level_not_presence(self):
        results=[]
        for r in self.rows[2]:
            p=self.model.predict(r.views); i=LABELS.index("metaphor")
            if p.level_prediction[i] is not None:
                self.assertTrue(p.known[i])
                results.append(p.level_prediction[i])
        self.assertGreater(len(set(results)),10)
        self.assertTrue(all(0<=v<=63 for v in results))

    def test_unfitted_and_refit(self):
        with self.assertRaises(RuntimeError): Projector(("view",)).predict(self.rows[2][0].views)
        with self.assertRaises(RuntimeError): self.model.fit(*self.rows[:2])


    def test_directional_context_keeps_stock(self):
        x=np.random.default_rng(2).normal(size=(5,64))
        stock=x.mean(0)
        a=sequence_views(stock,x)
        b=sequence_views(stock,x,permutation=[4,3,2,1,0])
        np.testing.assert_array_equal(a[STOCK],b[STOCK])
        self.assertGreater(np.linalg.norm(a[ROLES]-b[ROLES]),.1)
        self.assertGreater(np.linalg.norm(a[TRANSITIONS]-b[TRANSITIONS]),.1)
        for k in (ROLES,TRANSITIONS):
            self.assertAlmostEqual(np.linalg.norm(a[k]),1.)
        with self.assertRaises(ValueError): sequence_views(stock,x[:1])
        with self.assertRaises(ValueError): sequence_views(stock,x,permutation=[0]*5)

    def test_numeric_state_roundtrip(self):
        state=json.loads(json.dumps(self.model.state(),allow_nan=False))
        other=Projector.from_state(state)
        row=self.rows[2][3]
        self.assertEqual(self.model.predict(row.views),other.predict(row.views))
        self.assertEqual(self.model.fit_digest,other.fit_digest)
        state["schema_sha"]="wrong"
        with self.assertRaises(ValueError): Projector.from_state(state)

    def test_unknown_schema_proposal(self):
        with self.assertRaises(ValueError):
            Proposal("wrong",(False,)*64,(None,)*64,(None,)*64,(None,)*64,(None,)*64,("invalid",)*64)


if __name__=="__main__": unittest.main()
