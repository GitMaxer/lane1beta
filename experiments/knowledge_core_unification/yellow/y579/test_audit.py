import unittest,copy
from experiments.knowledge_core_unification.yellow.y579.audit import check_chem,match
class Audit(unittest.TestCase):
 def test_exact_imposed_boundary(self):
  a=dict(tick=60,phase='awake',atp=[.9]*4,ado=[.1]*4,global_ado=.1);b=copy.deepcopy(a);b['atp'][0]=.2;b['ado'][0]=.8;self.assertTrue(check_chem(a,b))
  for k,v in [('tick',61),('global_ado',.2),('phase','sleep')]:
   t={**b,k:v}
   with self.assertRaises(AssertionError):check_chem(a,t)
  for k,z,val in [('atp',1,.8),('ado',2,.2),('atp',0,.21)]:
   t=copy.deepcopy(b);t[k][z]=val
   with self.assertRaises(AssertionError):check_chem(a,t)
 def test_match_exact_fraction(self):
  a=dict(baseline='r',mass=[1,2],committed=3,tonic_units=0);b=dict(baseline='r',mass=[2,4],committed=4,tonic_units=2);self.assertEqual(match(a,b),dict(same_start=True,same_mass=True,same_window=False,same_tonic=False))
if __name__=='__main__':unittest.main()
