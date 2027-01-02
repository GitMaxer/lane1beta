import unittest
import numpy as np
from experiment import panel,read
class TestPrecision(unittest.TestCase):
 def test_natural(self):
  r=panel(999,64,2,32,128)['natural']
  self.assertEqual(r['final_cert'],32)
  self.assertEqual(r['wrong']+r['bound_viol']+r['fallback_bound_viol'],0)
 def test_ties_and_precision(self):
  x=np.array([[1.,0.],[1.,0.]])
  y=np.array([[[1.,0.],[1.,0.]],[[1.,0.],[1.+1e-8,0.]]])
  r=read(x,y,np.eye(2),np.eye(2),True)
  self.assertEqual(r['final_cert'],1)
  self.assertEqual(r['exact_ties'],1)
  self.assertEqual(r['wrong'],0)
  self.assertEqual(r['fallback_rows'],2)
 def test_no_false(self):
  for d in [16,64]:
   z=panel(1001,d,2,64,128)
   for k in ['natural','near']:
    r=z[k]
    self.assertEqual(r['wrong']+r['fast_wrong']+r['bound_viol']+r['fallback_bound_viol'],0)
    self.assertEqual(r['final_cert'],r['full64_cert'])
if __name__=='__main__':unittest.main()
