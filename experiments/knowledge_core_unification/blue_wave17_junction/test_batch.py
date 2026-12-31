import unittest
from dataclasses import replace
import numpy as np
from .test_path import PathTests
from .path import compile_path,read
from .batch import read_many

class BatchTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):PathTests.setUpClass();cls.base=PathTests
 def test_order_dedup_scalar_parity_and_no_alias(self):
  b=self.base;plan=compile_path(b.owner,b.model,b.program,('a','b'));p2=compile_path(b.owner,b.model,b.program,('b','a'));req=[]
  for p in (plan,p2):
   t=tuple(d for _,d,_ in p.mapping);req.extend([(p,{},t[:3]),(p,{},t[:3]),(p,{t[0]:1},t[1:3])])
  rows,r=read_many(b.owner,b.model,b.program,tuple(req));self.assertEqual(r['requests'],6);self.assertLess(r['unique_source_queries'],6)
  for a,row in zip(req,rows):
   status,q,_=read(b.owner,b.model,b.program,*a,location=b.model.location);self.assertEqual(row.status,status)
   if q is not None:np.testing.assert_allclose(row.probability,q,atol=1e-14,rtol=0)
  other=rows[1].probability.copy();rows[0].probability[:]=0;np.testing.assert_array_equal(rows[1].probability,other)
 def test_no_partial_output_from_bad_plan(self):
  b=self.base;plan=compile_path(b.owner,b.model,b.program,('a',));t=(plan.mapping[0][1],);forged=replace(plan,mapping=plan.mapping[::-1]);
  with self.assertRaisesRegex(ValueError,'forged'):read_many(b.owner,b.model,b.program,((plan,{},t),(forged,{},t)))
  with self.assertRaisesRegex(ValueError,'aggregate'):read_many(b.owner,b.model,b.program,((plan,{},tuple(i[1] for i in plan.mapping)),)*2000)

if __name__=='__main__':unittest.main()
