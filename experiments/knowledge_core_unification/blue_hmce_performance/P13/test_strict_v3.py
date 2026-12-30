"""Prove prior exact v2 behavior on valid input and safe numeric refusal."""
import copy,json,unittest
from test_strict_v2 import fixture
from qualification_strict_v2 import evaluate_strict_v2
from qualification_strict_v3 import evaluate_strict_v3,MAX_EXACT_INT

class TestV3(unittest.TestCase):
    def test_valid_same_exact_result(self):
        for verified in (True,False):
            d=fixture()
            self.assertEqual(evaluate_strict_v3(d,adapter_verified=verified),evaluate_strict_v2(d,adapter_verified=verified))
    def test_huge_integer_applied_or_aux(self):
        for key in ("applied","auxiliary"):
            d=fixture()
            for a in d["arms"].values():
                if key=="applied":
                    a["dose"][key]=10**1000
                else:
                    a["dose"][key]["encoder"]=10**1000
            with self.assertRaises(OverflowError):
                evaluate_strict_v2(d,adapter_verified=True)
            out=evaluate_strict_v3(d,adapter_verified=True)
            self.assertFalse(out["release_permitted"])
            self.assertTrue(out["invalid_numeric_dose_paths"])
            self.assertTrue(all(c["verdict"]=="NOT_QUALIFIED" and not c["release_permitted"] for c in out["comparisons"]))
    def test_nonfinite_and_nonrepresentable(self):
        for v in (float("nan"),float("inf"),-1.,MAX_EXACT_INT+1):
            d=fixture();d["arms"]["candidate"]["dose"]["applied"]=v
            out=evaluate_strict_v3(d,adapter_verified=True)
            self.assertEqual(out["comparisons"][0]["verdict"],"NOT_QUALIFIED")
            self.assertIn("candidate/dose/applied",out["invalid_numeric_dose_paths"])
            json.dumps(out,allow_nan=False)
    def test_no_upgrade_previous_refusal(self):
        d=fixture();d["arms"]["stock"]["complete"]=False
        self.assertEqual(evaluate_strict_v3(d,adapter_verified=True),evaluate_strict_v2(d,adapter_verified=True))

if __name__=="__main__":
    unittest.main()
