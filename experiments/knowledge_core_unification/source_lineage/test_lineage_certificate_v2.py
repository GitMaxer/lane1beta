"""Independent v2 receipt tests, pure with hostile structural/numeric changes."""
import unittest
from copy import deepcopy
from lineage_certificate_v2 import split,reconstruct,diagnostic_compare,digest

def fixture():
    return dict(status="observed",identity="x",occurrences=("o",),
      proof=(("o",(("g","w",0,"e"),)),),candidates=(("o",0.9),("z",-0.0)),
      geometry=(("o",(("giver","receiver",2),)),),direction=(0.125,)*64,execution_permitted=False)

class TestReceipt(unittest.TestCase):
    def test_lossless(self):
        a=fixture();s=split(a)
        self.assertEqual(digest(a),digest(reconstruct(s)))
        self.assertEqual(s["numeric"]["scores"][1],"-0x0.0p+0")
        self.assertEqual(diagnostic_compare(s,s)["numeric_exact"],True)
    def test_float_only_and_bound(self):
        a=fixture();b=deepcopy(a);b["candidates"]=(("o",0.90000001),("z",0.0))
        c=diagnostic_compare(split(a),split(b))
        self.assertTrue(c["structural_equal"] and c["within_diagnostic_bound"])
        self.assertFalse(c["numeric_exact"])
        b["direction"]=(0.125001,)*64
        self.assertFalse(diagnostic_compare(split(a),split(b))["within_diagnostic_bound"])
    def test_structural_not_tolerated(self):
        a=fixture()
        for k,v in [("identity","other"),("occurrences",("z",)),
                    ("proof",(("o",(("g","w",1,"e"),)),)),("geometry",(("o",(("giver","receiver",3),)),)),
                    ("candidates",tuple(reversed(a["candidates"]))),("status","conflict")]:
            b=deepcopy(a);b[k]=v
            self.assertFalse(diagnostic_compare(split(a),split(b))["structural_equal"])
    def test_invalid_and_tamper(self):
        a=fixture()
        for k,v in [("execution_permitted",True),("direction",(float("nan"),)*64),("direction",(0.1,)),("candidates",(("o",float("inf")),)),("candidates",(("o",1.01),))]:
            b=deepcopy(a);b[k]=v
            with self.assertRaises(ValueError):split(b)
        s=split(a);s["numeric"]["scores"][0]="0x1.0000000000000p+0"
        with self.assertRaises(ValueError):reconstruct(s)

if __name__=="__main__":unittest.main()
