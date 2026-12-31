import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
import torch
from dual import DualBank
def key(i=0,pos=0):return ("scope","giver","person","Mia",str(i),"partner",pos)
class Tests(unittest.TestCase):
    def setUp(self):
        self.x=torch.tensor([1.,0.,0.]);self.y=torch.tensor([0.,1.,0.]);self.b=DualBank()
        self.b.propose(key(),"s0",5,self.x,True);self.b.commit(lambda a:True)
    def test_primary_immutable_and_extra_not_visible_early(self):
        original=self.b.active[key()].read.clone()
        self.assertEqual(self.b.propose(key(),"s1",5,self.y,True),"pending_alternate")
        self.assertEqual(len(self.b.select(6,lambda a:True)),1)
        self.b.commit(lambda a:True)
        self.assertEqual(len(self.b.select(6,lambda a:True)),2)
        self.assertTrue(torch.equal(self.b.active[key()].read,original))
    def test_no_duplicate_or_unqualified(self):
        self.assertEqual(self.b.propose(key(),"s1",5,self.x,True),"same_trajectory")
        self.assertEqual(self.b.propose(key(),"s1",5,self.y,False),"not_qualified")
        self.assertEqual(len(self.b.pending),0)
    def test_refused_capture_discards_only_pending(self):
        self.b.propose(key(),"s1",5,self.y,True);self.b.commit(lambda a:False)
        self.assertEqual(len(self.b.active),1)
    def test_two_per_key_and_stale_reject(self):
        self.b.propose(key(),"s1",5,self.y,True);self.b.commit(lambda a:True)
        self.assertEqual(self.b.propose(key(),"s2",5,torch.tensor([0.,0.,1.]),True),"existing_dual")
        self.assertEqual(len(self.b.select(6,lambda a:a.source=="s0")),1)
    def test_current_same_target_and_position(self):
        self.assertEqual(len(self.b.select(5,lambda a:True)),0)
        self.assertEqual(self.b.propose(key(pos=2),"s1",6,self.y,True),"pending")
        with self.assertRaises(RuntimeError):self.b.propose(key(),"s2",6,self.y,True)
    def test_capacity_fail_closed(self):
        b=DualBank(cap=1);b.propose(key(),"s0",5,self.x,True);b.commit(lambda a:True)
        self.assertEqual(b.propose(key(),"s1",5,self.y,True),"cap")
if __name__=="__main__":unittest.main()
