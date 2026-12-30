import sys,unittest,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
from contrast import PeerBank,contrast
def k(ctx="north",name="Mia",pos=0):return ("scope","giver","person",name,ctx,"partner",pos)
class Tests(unittest.TestCase):
 def setUp(self):self.x=torch.tensor([1.,0.,0.,0.]);self.p=torch.nn.functional.normalize(torch.tensor([1.,.1,0.,0.]),dim=0)
 def test_away_and_matched_sham(self):
  a,r=contrast(self.x,[self.p],"true");b,s=contrast(self.x,[self.p],"sham")
  self.assertAlmostEqual(float(a.norm()),float(b.norm()),places=6)
  self.assertAlmostEqual(float(a@self.x),float(b@self.x),places=6)
  self.assertLess(r["peer_dot_after"],s["peer_dot_after"])
 def test_no_peer_no_mutation(self):
  z,r=contrast(self.x,[],"true");self.assertIs(z,self.x);self.assertFalse(r["applied"])
 def test_collinear_common_support(self):
  for m in ("true","sham"):
   z,r=contrast(self.x,[self.x],m);self.assertIs(z,self.x);self.assertFalse(r["applied"])
 def test_observed_only_after_actual_capture(self):
  b=PeerBank();b.propose(k("east"),"source",7,self.p,False)
  self.assertEqual(b.peers(k(),5,lambda a:True),[])
  b.commit(lambda a:True)
  self.assertEqual(len(b.peers(k(),5,lambda a:True)),1)
  self.assertEqual(b.select(5,lambda a:True),[])
 def test_source_target_role_and_position_gate(self):
  b=PeerBank();b.propose(k("east"),"source",7,self.p,False);b.commit(lambda a:True)
  self.assertEqual(b.peers(k(),7,lambda a:True),[])
  self.assertEqual(b.peers(k(name="other"),5,lambda a:True),[])
  self.assertEqual(b.peers(k(),5,lambda a:False),[])
  self.assertEqual(b.propose(k(pos=1),"source",50256,self.p,True),"not_onset")
 def test_no_trace_no_geometry(self):
  b=PeerBank();b.propose(k("east"),"source",7,self.p,False);b.commit(lambda a:False)
  self.assertEqual(b.peers(k(),5,lambda a:True),[])
if __name__=="__main__":unittest.main()
