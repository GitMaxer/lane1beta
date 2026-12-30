import sys,unittest,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
from mature import PrefixMaturation,EOS
class Tests(unittest.TestCase):
 def setUp(self):self.m=PrefixMaturation("adaptive");self.x=torch.tensor([1.,0.])
 def test_content_always_stock(self):
  self.assertEqual(self.m.inspect("s",0,5,lambda t,r:False),(1.,None))
 def test_gap_at_start(self):
  self.assertEqual(self.m.inspect("s",1,EOS,lambda t,r:True),(.25,False))
 def test_current_not_historical_qualification(self):
  self.m.inspect("s",0,5,lambda t,r:True);self.m.observed("s",0,5,self.x)
  self.assertEqual(self.m.inspect("s",1,EOS,lambda t,r:False),(.25,False))
  self.assertEqual(self.m.inspect("s",1,EOS,lambda t,r:True),(1.,True))
 def test_multiple_positions(self):
  for p,t in [(0,5),(1,7)]:
   self.m.inspect("s",p,t,lambda t,r:True);self.m.observed("s",p,t,self.x)
  self.assertEqual(self.m.inspect("s",2,EOS,lambda t,r:t==5),(.25,False))
  self.assertEqual(self.m.inspect("s",2,EOS,lambda t,r:True),(1.,True))
 def test_no_cross_lesson(self):
  self.m.inspect("s",0,5,lambda t,r:True);self.m.observed("s",0,5,self.x)
  self.assertEqual(self.m.inspect("other",1,EOS,lambda t,r:True),(.25,False))
 def test_fixed_control(self):
  m=PrefixMaturation("fixed");m.inspect("s",0,5,lambda t,r:True);m.observed("s",0,5,self.x)
  self.assertEqual(m.inspect("s",1,EOS,lambda t,r:True),(.25,True))
if __name__=="__main__":unittest.main()
