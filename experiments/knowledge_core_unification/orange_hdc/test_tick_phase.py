import unittest,numpy as np
from tick_phase import TickPhase,similarity
class TickPhaseTests(unittest.TestCase):
 def test_exact_grouping(self):
  rng=np.random.default_rng(42);f=rng.normal(size=127);o=rng.random(127)
  for fine in(16,24,32):
   x=TickPhase(f,o,fine,16)
   for tick in (0,1,2**fine-1,2**61+100):
    for dt in (0,1,501,2**65+133):
     self.assertTrue(np.array_equal(x.advance_fine(x.phase_fine(tick),dt),x.phase_fine(tick+dt)))
     expected=np.array([(int(p)*(tick+dt)+int(z))%2**fine for p,z in zip(x.rate,x.origin)],dtype=np.uint64)
     self.assertTrue(np.array_equal(expected,x.phase_fine(tick+dt)))
 def test_small_steps(self):
  x=TickPhase(np.array([1/128]),np.array([0.]),16,4)
  self.assertEqual(x.emit(1)[0],0);self.assertEqual(x.emit(32)[0],1);self.assertEqual(x.emit(128)[0],0)
  self.assertEqual(similarity(x.emit(0),x.emit(64),4),-1.)
  for v in (-1,1.5,True):
   with self.assertRaises(ValueError):x.emit(v)
if __name__=='__main__':unittest.main()
