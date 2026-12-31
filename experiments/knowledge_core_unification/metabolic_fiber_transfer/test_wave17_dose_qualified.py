"""Wave17 guard/comparator synthetic unit controls, not native evidence."""
import unittest
from copy import deepcopy
import numpy as np
from wave17_dose_qualified import *
from test_metabolic import FactorialFixture
from test_morphogenesis import Synthetic
from metabolic import collect, rms

class StrictReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Preflight checks exactly the same owner/state manifests used by the
        # legacy collector. Full legacy verification stays independently tested.
        p=FactorialFixture()
        cls.raw=dict(seed=p.seed,source=p.src.record(),conditions={s:p.prepare(s) for s in STATES},arms={s:{"off":{}} for s in STATES})
    def test_receipt_positive(self):
        self.assertIs(preflight_owner(self.raw),self.raw)
    def bad(self,modify):
        r=deepcopy(self.raw);modify(r)
        with self.assertRaises(ValueError):preflight_owner(r)
    def test_foreign_witness_even_consistent(self):
        self.bad(lambda r:[c.update(witness="c"*64) for c in r["conditions"].values()])
    def test_duplicate_shift_anchor(self):
        self.bad(lambda r:r["conditions"]["ado"].update(anchor=r["conditions"]["atp"]["anchor"]))
    def test_extra_state(self):
        self.bad(lambda r:r["conditions"].update(extra=r["conditions"]["base"]))
    def test_extra_condition_key(self):
        self.bad(lambda r:r["conditions"]["ado"].update(extra="irrelevant"))
    def test_bool_clock_rejected(self):
        self.bad(lambda r:[c.update(start=True) for c in r["conditions"].values()])
    def test_bool_numeric_rejected(self):
        self.bad(lambda r:r["conditions"]["base"]["atp"].__setitem__(0,True))
    def test_missing_arm_manifest(self):
        self.bad(lambda r:r["arms"].pop("ado"))

    def test_strict_streamed_full_factorial(self):
        def owners():
            for seed in SEEDS:
                p=FactorialFixture();p.seed=seed;p.p=Synthetic(seed=seed,sid="hold6");p.src=p.p.src
                yield collect(seed,p.src,p.prepare,p.run)
        result=verify_strict(dict(schema=SCHEMA,scope=SCOPE,owners=owners()))
        self.assertEqual(len(result["rows"]),3)
        self.assertEqual(result["interaction_nonzero"],72)
        self.assertFalse(result["runtime_promotion"])
        self.assertEqual(set(result["strict_positive_baseline_gain"]),set(STATES[1:]))

class DoseCap(unittest.TestCase):
    def fixture(self):
        u=[np.array([.1,0.,0.,0.]),np.array([.2,0.,0.,0.]),np.array([0.,.1,0.,0.]),np.array([0.,.05,0.,0.])]
        s=[(i,x,np.array([a]),{},True) for i,(x,a) in enumerate(zip(u,[1.,.8,.5,.5]))]
        m=[(i,x,np.array([a]),{},True) for i,(x,a) in enumerate(zip(u,[.5,1.,.9,.7]))]
        return s,m
    def test_expensive_winner_excluded_exact(self):
        s,m=self.fixture();out=compare_dose_cap(s,m,np.ones(1))
        self.assertEqual(out["stale"]["candidate"],0)
        self.assertEqual(out["matched"]["candidate"],2)
        self.assertEqual(out["eligible"],3)
        self.assertLessEqual(out["matched_cost"],out["cost_cap"])
        self.assertFalse(out["runtime_authority"])
    def test_null_reference_no_comparator(self):
        s,m=self.fixture();out=compare_dose_cap(s,m,np.zeros(1))
        self.assertIsNone(out["matched"]);self.assertEqual(out["status"],"no_stale_comparator")
    def test_unqualified_matched_is_shadow(self):
        s,m=self.fixture();m=[(*r[:4],False) for r in m]
        out=compare_dose_cap(s,m,np.ones(1));self.assertFalse(out["matched"]["permit"])
        self.assertEqual(out["status"],"unqualified_shadow_prediction")
    def test_differing_actions_rejected(self):
        s,m=self.fixture();r=m[0];m[0]=(r[0],r[1]+np.array([0.,.01,0.,0.]),*r[2:])
        with self.assertRaises(ValueError):compare_dose_cap(s,m,np.ones(1))
    def test_reordered_catalogue_rejected(self):
        s,m=self.fixture();m.reverse()
        with self.assertRaises(ValueError):compare_dose_cap(s,m,np.ones(1))
    def test_nan_prediction_rejected(self):
        s,m=self.fixture();r=m[0];m[0]=(*r[:2],np.array([np.nan]),*r[3:])
        with self.assertRaises(ValueError):compare_dose_cap(s,m,np.ones(1))
    def test_random_frozen_catalogues_exact_cost_and_best(self):
        rng=np.random.default_rng(20261231)
        for _ in range(50):
            acts=rng.uniform(-1,1,(32,D));acts*=rng.uniform(.1,BUDGET,(32,1))/np.abs(acts).sum(1,keepdims=True)
            target=rng.normal(size=16)
            s=[(i,u,rng.normal(size=16),{},True) for i,u in enumerate(acts)]
            m=[(i,u,rng.normal(size=16),{},True) for i,u in enumerate(acts)]
            out=compare_dose_cap(s,m,target);cap=out["cost_cap"]
            eligible=[(round(rms(y-target)/rms(target),12),round(float(u@u),12),i) for i,u,y,_,_ in m if float(u@u)<=cap]
            self.assertEqual(out["matched"]["candidate"],min(eligible)[-1])
            self.assertLessEqual(out["matched_cost"],cap)

if __name__=="__main__":unittest.main()
