import dataclasses,unittest
import numpy as np
from .fixture import design,source_fixture
from .audit_incremental_reserve import ALL,query_groups
from . import reserved_frame as reserve,incremental_reserve as inc

class IncrementalReserveTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.seed=11303;_,cls.source,_,_=design(cls.seed);owner,C,_,_=source_fixture(cls.seed+17000)
  cls.initial=reserve.fit(cls.source,tuple(k for k in ALL if k[0]<2 and k[1]<2),cls.seed)
  cls.Q1=query_groups(owner,C,cls.source,lambda x,y,c:x==2 and y<2)
  cls.Q2=query_groups(owner,C,cls.source,lambda x,y,c:x<2 and y==2)
  cls.Q3=query_groups(owner,C,cls.source,lambda x,y,c:x==2 and y==2)
  cls.first=inc.start(cls.source,cls.initial,cls.Q1,cls.seed,bound=4.0)
  cls.second=inc.extend(cls.source,cls.first,cls.Q2,cls.seed+2)
 def test_rank_and_byte_exact(self):
  self.assertGreater(self.second.added_rank,0)
  old=[(k,inc.encode(self.source,self.first,k)[1])for k in ALL]
  self.assertEqual(sum(v is not None for _,v in old),18)
  self.assertEqual(sum(inc.encode(self.source,self.second,k)[1]is not None for k in ALL),27)
  for k,v in old:
   if v is not None:self.assertTrue(np.array_equal(v,inc.encode(self.source,self.second,k)[1]))
 def test_exact_repeat_is_idempotent(self):
  self.assertIs(inc.extend(self.source,self.second,self.Q2,self.seed+22),self.second)
 def test_tampered_lease_refuses(self):
  bad=dataclasses.replace(self.second,added_rank=self.second.added_rank+1)
  with self.assertRaises(ValueError):inc.encode(self.source,bad,ALL[0])
  with self.assertRaises(ValueError):inc.extend(self.source,bad,self.Q3,self.seed)
 def test_radius_cannot_be_increased_retroactively(self):
  first=inc.start(self.source,self.initial,self.Q1,self.seed)
  with self.assertRaises(ValueError):inc.start(self.source,self.initial,self.Q1,self.seed,bound=first.bound*.9)
  second=inc.extend(self.source,first,self.Q2,self.seed+2)
  self.assertEqual(first.bound,second.expanded.bound)
  with self.assertRaises(ValueError):inc.extend(self.source,second,self.Q3,self.seed+3)
