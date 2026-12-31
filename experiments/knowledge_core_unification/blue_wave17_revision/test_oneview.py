import unittest
from ..blue_wave17_junction.benchmark import fixture,FACETS
from ..blue_wave17_junction.junction import fit
from ..global_merge.experience_core import ExperienceCore
from .tracker import compile,refresh as original,rebuild as original_full
from .oneview import refresh,rebuild
from .benchmark import revise

class OneViewTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.owner,cls.fq,cls.cq,cls.held,cls.hq,cls.dims=fixture(11821,'overlap-noisy',72,36,36);_,m,_=fit(cls.owner,cls.fq,cls.cq,FACETS);cls.tr=compile(cls.owner,m['junction'],cls.fq,cls.cq)
 def test_four_paths_exact(self):
  c=ExperienceCore.restore(self.owner.snapshot());revise(c,self.tr,3);a,_=refresh(c,self.tr);b,_=rebuild(c,self.tr);d,_=original(c,self.tr);e,_=original_full(c,self.tr)
  self.assertEqual(len({x.model.digest()for x in (a,b,d,e)}),1);self.assertEqual(a.fit_rows,b.fit_rows);self.assertEqual(a.cal_rows,e.cal_rows)
 def test_contradiction_refuses(self):
  c=ExperienceCore.restore(self.owner.snapshot());revise(c,self.tr,1,single=True)
  self.assertRaises(ValueError,refresh,c,self.tr);self.assertRaises(ValueError,rebuild,c,self.tr)

if __name__=='__main__':unittest.main()
