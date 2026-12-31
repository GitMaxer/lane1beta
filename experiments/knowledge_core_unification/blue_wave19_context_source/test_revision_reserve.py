import unittest,numpy as np
from .fixture import design,source_fixture,Source
from .signed_reserve import FIT,HELD
from .wave21_revision import revise_context
from .revision_reserve import compile,transition,encode,inverse
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_context_charts.charts import fit
from ..blue_wave17_hypergraph.benchmark import FACETS

class RevisionReserveTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  seed=11303;cls.seed=seed;_,cls.S0,_,_=design(seed);M,C,_,_=source_fixture(seed+17000);cls.G=tuple(c[2]for c in C);cls.Q=tuple(c[0]for c in C);cls.L=compile(cls.S0,FIT,cls.G,seed,bound=.2)
  M1=ExperienceCore.restore(M.snapshot());revise_context(M1,cls.S0.locations[0][1],cls.S0.axes[2]);m,_=fit(M1,C,FACETS);cls.S1=Source(M1,m['local_shared_theta'],cls.S0.axes,cls.S0.locations)
 def test_no_hidden_radius_growth(self):
  before=encode(self.S0,self.L,FIT[0])[1]
  with self.assertRaises(ValueError):transition(self.S0,self.S1,self.L,self.G,self.Q,self.seed+1)
  self.assertTrue(np.array_equal(before,encode(self.S0,self.L,FIT[0])[1]));self.assertIsNone(encode(self.S0,self.L,HELD[0])[1])
 def test_invalid_radial_sign_and_stale_generation(self):
  x=encode(self.S0,self.L,FIT[0])[1];u=np.asarray(self.L.initial.radial);bad=x-2*float(u@x)*u
  with self.assertRaises(ValueError):inverse(self.S0,self.L,bad)
  with self.assertRaises(ValueError):encode(self.S1,self.L,FIT[0])
if __name__=='__main__':unittest.main()
