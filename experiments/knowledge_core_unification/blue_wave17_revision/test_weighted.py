import unittest
from ..blue_wave17_junction.benchmark import FACETS
from ..blue_wave17_junction.junction import fit
from ..global_merge.experience_core import ExperienceCore
from .extend_benchmark import fixture
from .compact import compile
from .weighted import append
from .extend import QualificationError

class WeightedTests(unittest.TestCase):
 def data(self,kind):
  old,fq,cq,p,nf,nc,h0,h1=fixture(11941,kind,n=72,m=72,n2=54,m2=72,h=24);_,m,_=fit(old,fq,cq,FACETS);tr=compile(old,m['junction'],fq,cq);new=ExperienceCore.restore(old.snapshot());new.revise(p,expected_digest=new.digest());return old,fq,cq,nf,nc,tr,new
 def test_balanced_positive_and_numeric_weight_not_fact(self):
  old,fq,cq,nf,nc,tr,new=self.data('balanced');x,r=append(new,tr,fq,cq,nf,nc);self.assertEqual(x.predictive.theta,tr.model.theta);self.assertGreater(x.new_weight,0);self.assertTrue(r['counts_are_predictive_only']);self.assertGreater(r['guard']['new_lower'],0);self.assertEqual(sum(x.predictive.factors[0].counts),8*72+x.new_weight*54);self.assertRaises(ValueError,compile,new,x.predictive,fq+nf,cq+nc)
 def test_shift_is_refused_and_owner_untouched(self):
  old,fq,cq,nf,nc,tr,new=self.data('shift');pin=new.digest();self.assertRaises(QualificationError,append,new,tr,fq,cq,nf,nc);self.assertEqual(new.digest(),pin)

if __name__=='__main__':unittest.main()
