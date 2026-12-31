"""Detached strict P23 in-flight caps and no partial accepted mutation."""
import unittest,torch
from bounded_episode import BoundedEpisodeBank,EOS,MAX_OPEN
from credit import Bank
def key(p,entity="Mia"):return ("scope","giver","person",entity,"north","partner",p)
class Tests(unittest.TestCase):
    def setUp(self):self.x=torch.tensor([1.,0.],dtype=torch.float32)
    def test_exact_joint_and_cap(self):
        b=BoundedEpisodeBank(lambda x,t:True)
        self.assertEqual(b.propose(key(0),"s",5,self.x,True),"episode_observed")
        self.assertEqual(b.propose(key(1),"s",EOS,self.x,True),"episode_local_joint")
        self.assertEqual(b.commit(lambda a:True)["admitted"],2)
        b=BoundedEpisodeBank(lambda x,t:True,1);b.propose(key(0),"s",5,self.x,True)
        self.assertEqual(b.propose(key(1),"s",EOS,self.x,True),"episode_cap");self.assertFalse(b.pending)
    def test_all_or_no_capture(self):
        b=BoundedEpisodeBank(lambda x,t:True)
        for e in ("a","b"):
            b.propose(key(0,e),e,5,self.x,True);b.propose(key(1,e),e,EOS,self.x,True)
        def captured(a):
            if a.source=="b":raise RuntimeError("actual capture failed")
            return True
        with self.assertRaises(RuntimeError):b.commit(captured)
        self.assertFalse(b.active);self.assertEqual(len(b.pending),4)
        self.assertEqual(b.commit(lambda a:a.target!=EOS)["admitted"],0)
    def test_bound_and_width(self):
        b=BoundedEpisodeBank(lambda x,t:True)
        for i in range(MAX_OPEN):b.propose(key(0),"s"+str(i),5,self.x,True)
        self.assertEqual(len(b.episodes),MAX_OPEN)
        with self.assertRaises(RuntimeError):b.propose(key(0),"overflow",5,self.x,True)
        with self.assertRaises(RuntimeError):b.propose(key(1),"s0",EOS,torch.ones(3),True)
        self.assertEqual(len(b.episodes),MAX_OPEN)
        self.assertEqual(b.commit(lambda a:True)["missing_eos_or_position"],MAX_OPEN)
    def test_conflict_preflight_preserves_pending(self):
        b=BoundedEpisodeBank(lambda x,t:True)
        # Explicit malformed mixed pre-existing bank, no such actual P23 fixture claim.
        Bank.propose(b,key(1),"prior",7,self.x,True)
        b.propose(key(0),"s",5,self.x,True)
        with self.assertRaises(RuntimeError):b.propose(key(1),"s",EOS,self.x,True)
        self.assertEqual(set(b.pending),{key(1)});self.assertEqual(len(b.episodes["s"]),1)
    def test_incomplete_and_local_current(self):
        b=BoundedEpisodeBank(lambda read,target:target==EOS)
        b.propose(key(0),"s",5,self.x,True)
        self.assertEqual(b.propose(key(1),"s",EOS,self.x,True),"episode_refused")
        self.assertFalse(b.pending)
        b=BoundedEpisodeBank(lambda read,target:True);b.propose(key(0),"s",5,self.x,True)
        self.assertEqual(b.propose(key(2),"s",EOS,self.x,True),"episode_refused")
        with self.assertRaises(RuntimeError):b.propose(key(0),"x",True,self.x,True)
if __name__=="__main__":unittest.main()
