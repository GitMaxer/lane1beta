import unittest
from dataclasses import replace
from neuroenergetic_arbitration import Arbiter,Config,Context,context_of,MODES

def ctx(density=.8,retention=.7,gain=1.):
    return context_of(32,2,3,64,density,retention,gain)

def step(a,c,cost):
    d=a.choose(c,64)
    a.observe(d,int(cost[d.mode]*64))
    return d

class ArbitrationTests(unittest.TestCase):
    def test_selected_only_and_hysteresis(self):
        a=Arbiter();c=ctx()
        cost=dict(full=1000,always=600,periodic=800,reserved=900)
        ds=[step(a,c,cost) for _ in range(24)]
        self.assertEqual(ds[0].reason,"baseline_missing")
        self.assertEqual(ds[-1].mode,"always")
        self.assertEqual(a.exploration,6)
        self.assertTrue(all(d.mode in MODES for d in ds))
        for mode,samples in a.cells[c].samples.items():
            self.assertEqual(len(samples),min(a.config.window,sum(d.mode==mode for d in ds)))

    def test_context_isolated(self):
        a=Arbiter()
        c1,c2=ctx(),ctx(.0,.92,.1)
        x=dict(full=1000,always=500,periodic=800,reserved=900)
        y=dict(full=500,always=1000,periodic=900,reserved=800)
        for _ in range(24):
            step(a,c1,x);step(a,c2,y)
        self.assertEqual(a.cells[c1].incumbent,"always")
        self.assertEqual(a.cells[c2].incumbent,"full")
        self.assertEqual(len(a.cells),2)

    def test_budget_global_and_local(self):
        a=Arbiter(Config(global_exploration=3,per_context_exploration=2))
        cost=dict.fromkeys(MODES,1000)
        for _ in range(15):
            step(a,ctx(),cost);step(a,ctx(0.),cost)
        self.assertEqual(a.exploration,3)
        self.assertLessEqual(max(c.exploration for c in a.cells.values()),2)

    def test_stale_evidence_full(self):
        a=Arbiter(Config(max_age=6,window=3,global_exploration=12))
        cost=dict(full=1000,always=500,periodic=800,reserved=900)
        for _ in range(10):step(a,ctx(),cost)
        for _ in range(8):step(a,ctx(0.),cost)
        self.assertEqual(step(a,ctx(),cost).reason,"baseline_missing")

    def test_drift_reset_no_budget_reset(self):
        a=Arbiter(Config(drift_ratio=1.2,drift_patience=2))
        c=ctx();cost=dict(full=1000,always=500,periodic=800,reserved=900)
        for _ in range(24):step(a,c,cost)
        old=a.exploration
        for _ in range(2):step(a,c,dict.fromkeys(MODES,3000))
        self.assertEqual(a.drift_resets,1)
        self.assertEqual(a.exploration,old)
        self.assertEqual(step(a,c,cost).reason,"baseline_missing")

    def test_ambiguous_measurements_hold(self):
        a=Arbiter(Config(margin=.1));cost=dict(full=1000,always=950,periodic=970,reserved=990)
        for _ in range(24):d=step(a,ctx(),cost)
        self.assertEqual(d.mode,"full")

    def test_capacity_fallback(self):
        a=Arbiter(Config(max_contexts=1))
        cost=dict.fromkeys(MODES,1000)
        step(a,ctx(),cost)
        self.assertEqual(step(a,ctx(0.),cost).reason,"context_capacity")
        self.assertEqual(len(a.cells),1)

    def test_receipt_identity_and_validation(self):
        a=Arbiter();d=a.choose(ctx(),64)
        with self.assertRaises(ValueError):a.choose(ctx(),64)
        with self.assertRaises(ValueError):a.observe(replace(d),1000)
        with self.assertRaises(ValueError):a.observe(d,0)
        with self.assertRaises(ValueError):a.observe(d,True)
        a.observe(d,1000)
        with self.assertRaises(ValueError):a.observe(d,1000)
        with self.assertRaises(ValueError):a.choose(ctx(),32)

    def test_context_features(self):
        self.assertNotEqual(ctx(.1,.7,1.),ctx(.1,.92,1.))
        self.assertNotEqual(ctx(.1,.7,1.),ctx(.1,.7,.1))
        self.assertNotEqual(ctx(.1,.7,1.),ctx(.8,.7,1.))

    def test_identical_prefix_no_future(self):
        a,b=Arbiter(),Arbiter()
        cost=dict(full=1000,always=500,periodic=800,reserved=900)
        for _ in range(20):
            self.assertEqual(step(a,ctx(),cost),step(b,ctx(),cost))
        self.assertEqual(a.history,b.history)

    def test_invalid_config(self):
        for kwargs in (dict(window=1),dict(margin=1),dict(max_contexts=0),
                       dict(global_exploration=-1),dict(drift_ratio=1)):
            with self.assertRaises(ValueError):Config(**kwargs)
        with self.assertRaises(ValueError):context_of(32,2,3,64,1.1,.7,1.)

if __name__=="__main__":unittest.main()
