import sys,unittest,torch,math
from pathlib import Path
for v in (19,28,29):sys.path.insert(0,str(Path(__file__).resolve().parents[1]/f"purple_context_v{v}"))
from compensation import compensate
class T(unittest.TestCase):
 def setUp(self):self.x=torch.tensor([1.,0.]);self.y=torch.tensor([math.cos(.65),math.sin(.65)]);self.r=dict(applied=True,angle=.65)
 def test_exact_self_leverage_and_norm_dose(self):
  a,r=compensate(self.x,self.y,self.r,"true");b,s=compensate(self.x,self.y,self.r,"dose")
  self.assertAlmostEqual(float(a@self.x),1.,places=6);self.assertAlmostEqual(float(a.norm()),float(b.norm()),places=6);self.assertLess(float(a.norm()),1.5)
 def test_noop(self):
  x,r=compensate(self.x,self.x,dict(applied=False,angle=0.),"true");self.assertIs(x,self.x)
 def test_invalid_dimension(self):
  with self.assertRaises(RuntimeError):compensate(self.x,torch.ones(3),self.r,"true")
if __name__=="__main__":unittest.main()
