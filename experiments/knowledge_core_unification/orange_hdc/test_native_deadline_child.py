import sys,time,unittest
from native_deadline_child import run_until_deadline
class NativeDeadline(unittest.TestCase):
 def test_completed_and_no_admission(self):
    self.assertEqual(run_until_deadline([sys.executable,'-c','pass'],time.time()+10),(0,False))
    self.assertEqual(run_until_deadline([sys.executable,'-c','raise SystemExit(9)'],time.time()-1),(None,True))
 def test_only_admitted_child_interrupted(self):
    t=time.monotonic();rc,cutoff=run_until_deadline([sys.executable,'-c','import time; time.sleep(20)'],time.time()+.4)
    self.assertTrue(cutoff);self.assertIsNotNone(rc);self.assertLess(time.monotonic()-t,10)
