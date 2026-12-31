import unittest
from .extend_benchmark import fixture
from ..blue_wave17_junction.benchmark import FACETS
from ..blue_wave17_junction.junction import fit,infer
from ..global_merge.experience_core import ExperienceCore
from .compact import compile
from .extend import append

class ExtendTests(unittest.TestCase):
 def test_stable_append_and_old_owner(self):
  o,f,c,p,nf,nc,h0,h1=fixture(11903,'balanced',72,36,54,36,27);_,m,_=fit(o,f,c,FACETS);tr=compile(o,m['junction'],f,c);new=ExperienceCore.restore(o.snapshot());new.revise(p,expected_digest=new.digest());x,r=append(new,tr,f,c,nf,nc)
  self.assertEqual(x.model.theta,tr.model.theta);self.assertEqual(x.model.fit_rows,126);self.assertTrue(r['counts_rebuild_exact']);self.assertTrue(tr.model.current(o));self.assertFalse(tr.model.current(new))
 def test_duplicate_source_and_shift_refused(self):
  o,f,c,p,nf,nc,h0,h1=fixture(11903,'shift',72,36,48,36,24);_,m,_=fit(o,f,c,FACETS);tr=compile(o,m['junction'],f,c);new=ExperienceCore.restore(o.snapshot());new.revise(p,expected_digest=new.digest());self.assertRaises(ValueError,append,new,tr,f,c,f,nc);self.assertRaises(ValueError,append,new,tr,f,c,nf,nc)

if __name__=='__main__':unittest.main()
