import unittest
from dataclasses import replace
from ..blue_wave17_junction.benchmark import fixture,FACETS
from ..blue_wave17_junction.junction import fit
from ..global_merge.experience_core import ExperienceCore
from .tracker import compile as full_compile
from .oneview import rebuild
from .compact import compile,refresh
from .benchmark import revise

class CompactTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.owner,cls.fq,cls.cq,cls.held,cls.hq,cls.dims=fixture(11831,'overlap-noisy',72,36,36);_,m,_=fit(cls.owner,cls.fq,cls.cq,FACETS);cls.full=full_compile(cls.owner,m['junction'],cls.fq,cls.cq);cls.c=compile(cls.owner,m['junction'],cls.fq,cls.cq)
 def test_exact_and_compact(self):
  x=ExperienceCore.restore(self.owner.snapshot());revise(x,self.full,3);a,r=refresh(x,self.c,self.fq,self.cq);b,_=rebuild(x,self.full);self.assertEqual(a.model.digest(),b.model.digest());self.assertEqual(a.model.theta,self.c.model.theta);self.assertEqual(r['changed_fit'],3);self.assertLess(len(a.wire()),self.full.cache_bytes()/5)
 def test_wrong_inventory_forgery_conflict(self):
  self.assertRaises(ValueError,refresh,self.owner,self.c,self.fq[::-1],self.cq);self.assertRaises(ValueError,refresh,self.owner,replace(self.c,fit_labels=self.c.fit_labels[::-1]),self.fq,self.cq)
  x=ExperienceCore.restore(self.owner.snapshot());revise(x,self.full,1,single=True);self.assertRaises(ValueError,refresh,x,self.c,self.fq,self.cq)

if __name__=='__main__':unittest.main()
