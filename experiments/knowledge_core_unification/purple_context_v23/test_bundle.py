import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
import torch
from bundle import EpisodeBank,EOS
def key(p):return ("scope","giver","person","Mia","north","partner",p)
class Tests(unittest.TestCase):
 def setUp(self):self.x=torch.tensor([1.,0.]);self.y=torch.tensor([0.,1.])
 def test_stop_alone_rejected(self):
  b=EpisodeBank(lambda x,t:True);self.assertEqual(b.propose(key(1),"s",EOS,self.y,True),"episode_refused")
  self.assertEqual(b.commit(lambda a:True)["admitted"],0)
 def test_lexical_failed_after_stop(self):
  b=EpisodeBank(lambda x,t:t==EOS);b.propose(key(0),"s",5,self.x,True)
  self.assertEqual(b.propose(key(1),"s",EOS,self.y,True),"episode_refused");self.assertFalse(b.pending)
 def test_joint_qualification_and_capture(self):
  b=EpisodeBank(lambda x,t:True);b.propose(key(0),"s",5,self.x,True)
  self.assertFalse(b.pending);self.assertEqual(b.propose(key(1),"s",EOS,self.y,True),"episode_local_joint")
  self.assertEqual(len(b.pending),2);self.assertEqual(b.commit(lambda a:True)["admitted"],2)
 def test_no_cross_wrapper_join(self):
  b=EpisodeBank(lambda x,t:True);b.propose(key(0),"s1",5,self.x,True)
  b.propose(key(1),"s2",EOS,self.y,True);self.assertEqual(b.commit(lambda a:True)["admitted"],0)
 def test_missing_continuation_refuses(self):
  b=EpisodeBank(lambda x,t:True);b.propose(key(0),"s",5,self.x,True)
  self.assertEqual(b.propose(key(2),"s",EOS,self.y,True),"episode_refused")
 def test_all_or_no_cap(self):
  b=EpisodeBank(lambda x,t:True,cap=1);b.propose(key(0),"s",5,self.x,True)
  self.assertEqual(b.propose(key(1),"s",EOS,self.y,True),"episode_cap");self.assertFalse(b.pending)
 def test_unqualified_actual_writer_capture(self):
  b=EpisodeBank(lambda x,t:True);b.propose(key(0),"s",5,self.x,True);b.propose(key(1),"s",EOS,self.y,True)
  self.assertEqual(b.commit(lambda a:False)["admitted"],0)
 def test_partial_capture_refuses_whole_bundle(self):
  b=EpisodeBank(lambda x,t:True);b.propose(key(0),"s",5,self.x,True);b.propose(key(1),"s",EOS,self.y,True)
  self.assertEqual(b.commit(lambda a:a.target!=EOS)["admitted"],0)
if __name__=="__main__":unittest.main()
