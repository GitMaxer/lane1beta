import unittest,types,torch,math
from adaptive_credit import propose,factor,nominal,Contract,EOS
def NS(**kw):return types.SimpleNamespace(**kw)
class AdaptiveTests(unittest.TestCase):
 def setUp(self):
  self.cases=[dict(alternative=[11376,3108]),dict(alternative=[5897,11376,3108])]
 def test_deficit_direction(self):
  a,_=propose(.5,-.4,.2);b,_=propose(.5,.2,-.4)
  self.assertGreater(a,.5);self.assertLess(b,.5)
 def test_eventless_no_update(self):self.assertEqual(propose(.63,None,.0)[0],.63)
 def test_stable_and_bounded(self):
  self.assertEqual(propose(.5,.2,.3)[0],.5)
  a=.5
  for i in range(100):a,_=propose(a,-10.,.3)
  self.assertTrue(.5<a<=.75)
 def test_conserved(self):
  for a in (.25,.5,.75):
   s={'11376':a};self.assertEqual(nominal(self.cases,s),{'11376':1.,'3108':1.,'5897':1.});self.assertEqual(factor(self.cases,EOS,2,s),1.)
 def test_bad_feedback(self):
  for x in (float('nan'),float('inf')):
   with self.assertRaises(AssertionError):propose(.5,x,.2)
class ContractTests(unittest.TestCase):
 def setUp(self):
  self.c=NS(chemistry=NS(tick=4),moe_cortex=NS(global_clock_tick=4,synaptic_mesh=NS(total_steps=4)))
  self.l=NS(token_to_col={11376:0,3108:1,EOS:2},last_spike_nonzero=True,w_projector=torch.zeros(516,5),token_ids=[11376,3108,EOS])
  self.x=torch.ones(516);self.st=dict(wave=1,i=0,pos=0,target=11376,current=self.x)
  self.case=[dict(alternative=[11376,3108])]
 def test_foreign_owner(self):
  with self.assertRaises(AssertionError):Contract(self.l,self.c).begin(NS(),NS(language_onset=True),11376,self.st,self.case)
 def test_strict_phase(self):
  for flag in (1,"yes",False):
   with self.assertRaises(AssertionError):Contract(self.l,self.c).begin(self.l,NS(language_onset=flag),11376,self.st,self.case)
 def test_bad_target(self):
  with self.assertRaises(AssertionError):Contract(self.l,self.c).begin(self.l,NS(language_onset=True),3108,self.st,self.case)
 def test_stale_duplicate(self):
  c=Contract(self.l,self.c);c.begin(self.l,NS(language_onset=True),11376,self.st,self.case);c.end(dict(loss_status='eventless'))
  with self.assertRaises(AssertionError):c.begin(self.l,NS(language_onset=True),11376,self.st,self.case)
 def test_bad_shape(self):
  c=Contract(self.l,self.c);c.begin(self.l,NS(language_onset=True),11376,self.st,self.case)
  with self.assertRaises(AssertionError):c.write(self.l.w_projector,self.x,torch.zeros(50257),self.st)
 def test_non_event_cannot_write(self):
  self.l.last_spike_nonzero=False;c=Contract(self.l,self.c);c.begin(self.l,NS(language_onset=True),11376,self.st,self.case)
  with self.assertRaises(AssertionError):c.write(self.l.w_projector,self.x,torch.zeros(50257),self.st)
 def test_valid_and_duplicate_write(self):
  self.l.w_projector=torch.zeros(516,50257);self.l.token_ids=list(range(50257));self.l.token_to_col={k:k for k in self.l.token_ids}
  c=Contract(self.l,self.c);c.begin(self.l,NS(language_onset=True),11376,self.st,self.case)
  error=torch.zeros(50257);c.write(self.l.w_projector,self.x,error,self.st)
  with self.assertRaises(AssertionError):c.write(self.l.w_projector,self.x,error,self.st)
  self.assertTrue(c.end(dict(loss_status='scored'))['used'])
 def test_nonfinite_error(self):
  self.l.w_projector=torch.zeros(516,50257);self.l.token_ids=list(range(50257));self.l.token_to_col={k:k for k in self.l.token_ids}
  c=Contract(self.l,self.c);c.begin(self.l,NS(language_onset=True),11376,self.st,self.case)
  error=torch.zeros(50257);error[0]=float('nan')
  with self.assertRaises(AssertionError):c.write(self.l.w_projector,self.x,error,self.st)
 def test_scored_without_write_fails(self):
  c=Contract(self.l,self.c);c.begin(self.l,NS(language_onset=True),11376,self.st,self.case)
  with self.assertRaises(AssertionError):c.end(dict(loss_status='scored'))
if __name__=='__main__':unittest.main()
