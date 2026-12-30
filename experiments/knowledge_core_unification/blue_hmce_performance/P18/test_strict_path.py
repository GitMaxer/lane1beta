import dataclasses,unittest,hashlib
from strict_path_audit import *
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def actual(s,n,t0,t1,a,b,event=True):return Actual(s,event,n,t0,t1,a,b,int(event),h(f'{s.index}|{a}|{b}'))
class Tests(unittest.TestCase):
 def setUp(self):
  self.a=Anchor(h('owner'),h('W0'),0);self.s=(Slot(0,h('source'),'lesson',0,'ONSET',h('teacher0')),Slot(1,h('source'),'lesson',1,'STOP',h('teacher1')))
  r=(actual(self.s[0],1.,0,4,h('W0'),h('R1')),actual(self.s[1],1.,4,8,h('R1'),h('R2')))
  self.ref=FrozenReference(self.a,self.a,self.s,r,((1,2,3,4),(5,6,7,8)),(h('source'),))
 def arm(self,t=4):
  r=(actual(self.s[0],.65,0,t,h('W0'),h('X1')),actual(self.s[1],.65,t,8,h('X1'),h('X2')))
  return Arm(self.a,self.a,r,(tuple(range(1,t+1)),tuple(range(t+1,9))),self.ref.digest)
 def test_qualified(self):self.assertTrue(score(self.ref,self.ref.digest,self.arm())['qualified_W_and_observed_tick_path'])
 def test_timing(self):
  x=score(self.ref,self.ref.digest,self.arm(2));self.assertTrue(x['matched_W_path_and_event_mask']);self.assertFalse(x['qualified_W_and_observed_tick_path'])
 def test_reference_mutation(self):
  with self.assertRaises(dataclasses.FrozenInstanceError):self.ref.fraction=.8
  r=dataclasses.replace(self.ref,stock=(self.ref.stock[0],dataclasses.replace(self.ref.stock[1],applied=2.)))
  with self.assertRaises(RuntimeError):score(r,self.ref.digest,self.arm())
 def test_tolerances(self):
  with self.assertRaises(RuntimeError):dataclasses.replace(self.ref,abs_tol=.01)
  with self.assertRaises(RuntimeError):dataclasses.replace(self.ref,rel_tol=.01)
 def test_pairwise_separate(self):
  x=paired(self.ref,self.ref.digest,(self.arm(),self.arm(2)));self.assertTrue(x['matched_W_path_and_event_mask']);self.assertFalse(x['matched_observed_teacher_tick_path']);self.assertFalse(x['qualified_W_and_observed_tick_path'])
 def test_held_source(self):
  with self.assertRaises(RuntimeError):dataclasses.replace(self.ref,train_sources=(h('other'),))
 def test_restore(self):
  a=dataclasses.replace(self.arm(),restored=Anchor(h('other'),h('W0'),0))
  with self.assertRaises(RuntimeError):score(self.ref,self.ref.digest,a)
 def test_gap(self):
  a=dataclasses.replace(self.arm(),windows=((1,3,4),(5,6,7,8)))
  with self.assertRaises(RuntimeError):score(self.ref,self.ref.digest,a)
if __name__=='__main__':unittest.main()
