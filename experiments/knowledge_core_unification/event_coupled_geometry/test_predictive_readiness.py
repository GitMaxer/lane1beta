"""RFC24-S1 mechanical controls; model trained from primary FIT receipts."""
import copy,json,unittest
from pathlib import Path
import numpy as np
from predictive_readiness import *

MODEL=json.loads(Path(__file__).with_name("predictive_model.json").read_text())

class PredictiveTests(unittest.TestCase):
    def test_frozen_model(self):
        validate(MODEL)
        self.assertEqual(MODEL["fit_owners"],list(FIT))
        self.assertTrue(set(SEEDS).isdisjoint(FIT))
        self.assertFalse(MODEL["runtime_authority"])

    def test_tamper(self):
        m=copy.deepcopy(MODEL);m["threshold"]=.50
        with self.assertRaisesRegex(ValueError,"freeze"):validate(m)

    def test_initial_refractory_not_lag(self):
        r=np.full(N,2.);e=np.ones(N)
        x=features(0,0,1,r,e);y=features(1,0,1,r,e)
        self.assertEqual(x[14],0);self.assertEqual(x[15],0)
        self.assertEqual(y[14],1);self.assertEqual(y[15],1)

    def test_single_pulse_and_exact_budget(self):
        q=PredictiveProgram(1,-1,MODEL)
        d=q.schedule(np.zeros((T,N)),np.ones((T,N)))
        self.assertEqual(np.count_nonzero(np.any(d!=0,axis=1)),1)
        self.assertAlmostEqual(np.sum(d*d),AMP**2)
        self.assertTrue(np.all(d[4:]==0))

    def test_no_future_and_forced_deadline(self):
        q=PredictiveProgram(2,1,MODEL)
        r=np.zeros((T,N));e=np.ones((T,N))
        d=q.schedule(r,e);t=np.flatnonzero(np.any(d!=0,axis=1))[0]
        r[t+1:]=2;e[t+1:]=.1
        self.assertTrue(np.array_equal(d,q.schedule(r,e)))
        self.assertTrue(q.decision(3,False,r[3],e[3]))
        self.assertFalse(q.decision(4,False,r[4],e[4]))
        self.assertFalse(q.decision(3,True,r[3],e[3]))

    def test_option_label_zero_effect(self):
        self.assertEqual(utility(0.),0.)
        self.assertGreater(utility(.02),utility(.01))

    def test_fit_rows_guard(self):
        with self.assertRaisesRegex(ValueError,"FIT inventory"):
            extract_fit({"tape":{"fit":{str(s):{} for s in SEEDS}}})

if __name__=="__main__":unittest.main()
