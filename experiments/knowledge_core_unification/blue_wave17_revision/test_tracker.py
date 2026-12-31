import unittest
from dataclasses import replace
from ..blue_wave17_junction.benchmark import fixture,FACETS
from ..blue_wave17_junction.junction import fit,infer
from ..global_merge.experience_core import ExperienceCore
from .tracker import compile,refresh,rebuild
from .benchmark import revise

class TrackerTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.owner,cls.fq,cls.cq,cls.held,cls.hq,cls.dims=fixture(11801,'overlap-noisy',144,72,36);_,m,_=fit(cls.owner,cls.fq,cls.cq,FACETS);cls.model=m['junction'];cls.tr=compile(cls.owner,cls.model,cls.fq,cls.cq)
 def test_exact_signed_delta_and_frozen_theta(self):
  x=ExperienceCore.restore(self.owner.snapshot());revise(x,self.tr,3);new,r=refresh(x,self.tr);full,_=rebuild(x,self.tr);self.assertEqual(new.model.digest(),full.model.digest());self.assertEqual(new.model.theta,self.model.theta);self.assertEqual(r['changed_fit'],3);self.assertEqual(r['verified_unchanged'],213);self.assertEqual(infer(x,self.model,{},FACETS,location=self.model.location)[0],'stale')
 def test_conflict_requires_refit_no_silent_pins(self):
  x=ExperienceCore.restore(self.owner.snapshot());revise(x,self.tr,1,single=True)
  with self.assertRaises(ValueError):refresh(x,self.tr)
 def test_forged_cache_refused(self):
  forged=replace(self.tr,fit_rows=self.tr.fit_rows[::-1]);self.assertRaises(ValueError,refresh,self.owner,forged)
 def test_no_change_exact_identity(self):
  new,r=refresh(self.owner,self.tr);self.assertEqual(new.model.digest(),self.model.digest());self.assertEqual(r['changed_cells'],0);self.assertEqual(r['verified_unchanged'],216)

if __name__=='__main__':unittest.main()
