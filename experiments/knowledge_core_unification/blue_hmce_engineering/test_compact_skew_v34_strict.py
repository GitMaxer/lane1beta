import unittest,numpy as np
from compact_skew_operator_v34 import PairOperator,Compact,SkewCompact
from skew_role_operator_v33 import base_operator,polar_skew
from local_identity_geometry_v29 import unit,project
from compact_skew_operator_v34_strict import StrictOperator
class Test(unittest.TestCase):
 def test_pair_exact_and_uint_refusal(self):
  x=np.arange(64,dtype=np.float64);a=StrictOperator("pair")
  self.assertEqual(a.apply(x).tobytes(),PairOperator().apply(x).tobytes())
  self.assertFalse(np.array_equal(PairOperator().apply(x.astype(np.uint8)).astype(float),a.apply(x)))
  with self.assertRaises(ValueError):a.apply(x.astype(np.uint8))
 def test_exact_factors_and_receipt(self):
  rng=np.random.default_rng(3499);a=np.stack([unit(x)for x in rng.normal(size=(4,64))]);d=np.stack([project(x,y)for x,y in zip(rng.normal(size=(4,64)),a)]);J,_=polar_skew(base_operator(),a,d)
  x=rng.normal(size=(8,64))
  for mode,C in (("factor",Compact),("skew",SkewCompact)):
   d=C(J);o=StrictOperator(mode,J);self.assertEqual(d.apply(x).tobytes(),o.apply(x).tobytes())
   self.assertTrue(all(o.receipt[k]==v for k,v in d.receipt.items()))
   old=o.receipt;out=o.apply(x);Jcopy=J.copy();J[0,0]=1.;old["factor_sha"]="malformed";self.assertNotEqual(o.receipt["factor_sha"],"malformed");self.assertEqual(out.tobytes(),o.apply(x).tobytes());J[:]=Jcopy
   with self.assertRaises((AttributeError,TypeError)):o._left=b""
 def test_malformed(self):
  a=StrictOperator("pair")
  for x in (np.zeros(63),np.zeros((1,1,64)),np.zeros(64,dtype=np.complex128),np.full(64,np.nan),[0.]*64):
   with self.assertRaises(ValueError):a.apply(x)
  with self.assertRaises(ValueError):StrictOperator("factor",np.full((64,64),np.nan))
 def test_mutable_original_negative(self):
  x=np.ones(64);m=base_operator();d=Compact(m);r=d.receipt.copy();base=d.apply(x);d.left[0,0]=d.right[0,0]=1.
  self.assertEqual(r,d.receipt);self.assertFalse(np.array_equal(base,d.apply(x)))
if __name__=="__main__":unittest.main()
