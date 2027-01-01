import unittest
from dataclasses import replace
import numpy as np
if __package__:
 from .recovery_panel import Observation,Expected,prepare,fit_recovery
else:
 from recovery_panel import Observation,Expected,prepare,fit_recovery

EOS=2;PIN_A='a'*64;PIN_B='b'*64

def obs(source,session,position,target,selected,row,*,event=True,natural=False):
 return Observation.capture(source,'fit0',PIN_A if source=='A' else PIN_B,session,position,target,selected,event,natural,np.array(row,dtype='f8'))

class Test(unittest.TestCase):
 def setUp(self):
  self.e=np.eye(3);self.W=np.array([[.5,-.5,-1.],[0,0,0],[-.5,-.5,1.]],dtype='f8')
  self.expected=(Expected('A','fit0',PIN_A,0,True),Expected('B','fit0',PIN_B,1,False));self.hist=(obs('A','historical',0,0,0,self.e[0]),obs('A','historical',1,EOS,EOS,self.e[2],natural=True))
  self.curr=(obs('A','current',0,0,0,self.e[0]),obs('A','current',1,EOS,EOS,self.e[2],natural=True),obs('B','current',0,1,0,self.e[0]+.1*self.e[1]),obs('B','current',1,EOS,EOS,self.e[2],natural=True))
 def prep(self,curr=None,hist=None,expected=None):return prepare(self.expected if expected is None else expected,self.hist if hist is None else hist,self.curr if curr is None else curr,eos_id=EOS,width=3)
 def test_margin_recovery_not_exact_old_logits(self):
  p=self.prep();self.assertEqual(p.status,'content_recovery_pending_earned_eos');self.assertEqual(p.missing_current_eos,(('B','fit0'),));self.assertEqual(p.ignored_wrong_prefix,(('B','fit0'),));self.assertEqual(len(p.rows),5)
  r=fit_recovery(self.W,p,eos_id=EOS,cap=3.,margin=.1,guard=.001)
  self.assertEqual(r['status'],'content_recovery_pending_earned_eos',r);self.assertEqual(r['solve'].protected_rank,0);self.assertGreaterEqual(min(r['solve'].fit_margins),.1);self.assertLess(r['solve'].represented_norm,3.)
  stricter=fit_recovery(self.W,p,eos_id=EOS,cap=3.,margin=.1,guard=.001,exact_historical_control=True);self.assertEqual(stricter['status'],'global_budget_infeasible')
  # Subsequent actual FIT correct-prefix / eventful EOS row becomes admissible;
  # joint solve again from same original W, not previous candidate.
  current=self.curr[:2]+(replace(self.curr[2],actual_selected=1),self.curr[3]);q=self.prep(curr=current);self.assertEqual(q.status,'joint_current_rows_available');self.assertEqual(len(q.rows),6)
  j=fit_recovery(self.W,q,eos_id=EOS,cap=3.,margin=.1,guard=.001);self.assertEqual(j['status'],'joint_current_rows_available');self.assertGreaterEqual(min(j['solve'].fit_margins),.1)
 def test_no_observation_no_teacher_refusal(self):
  p=self.prep(curr=self.curr[:2]+(replace(self.curr[2],eventful=False,actual_selected=None),self.curr[3]));self.assertEqual(p.status,'refused');self.assertEqual(p.missing_current_first,(('B','fit0'),));self.assertIsNone(fit_recovery(self.W,p,eos_id=EOS,cap=3.)['solve'])
  self.assertEqual(self.prep(curr=self.curr[:2]).status,'refused')
  self.assertEqual(self.prep(hist=self.hist[:1]).reason,'missing_or_unqualified_historical_chain')
  with self.assertRaises(ValueError):self.prep(curr=self.curr[:2]+(replace(self.curr[2],expected_target=0),self.curr[3]))
  with self.assertRaises(ValueError):self.prep(curr=self.curr[:2]+(replace(self.curr[2],source_pin='c'*64),self.curr[3]))
 def test_exact_collision_and_eventful_eos_pending(self):
  c=self.curr[:2]+(obs('B','current',0,1,0,self.e[0]),);p=self.prep(curr=c);r=fit_recovery(self.W,p,eos_id=EOS,cap=100.)
  self.assertEqual(r['status'],'global_infeasible');self.assertEqual(r['reason'],'exact_conflicting_read_rows')
  c=self.curr[:2]+(replace(self.curr[2],actual_selected=1),replace(self.curr[3],eventful=False,actual_selected=None,natural_eos=False));p=self.prep(curr=c);self.assertEqual(p.status,'content_recovery_pending_earned_eos');self.assertEqual(p.missing_current_eos,(('B','fit0'),))
 def test_multiple_actual_sessions_are_not_overwritten(self):
  h=self.hist+tuple(replace(r,session='historical:second') for r in self.hist)
  c=self.curr+tuple(replace(r,session='current:second') for r in self.curr[:2]+(replace(self.curr[2],actual_selected=1),self.curr[3]))
  p=self.prep(curr=c,hist=h);self.assertEqual(p.status,'joint_current_rows_available');self.assertEqual(len(p.historical),4);self.assertEqual(len(p.current),7);self.assertEqual(len(p.ignored_wrong_prefix),1)
  r=fit_recovery(self.W,p,eos_id=EOS,cap=3.,margin=.1,guard=.001);self.assertEqual(r['status'],'joint_current_rows_available')
  # A second observed eventless current first row cannot silently disappear.
  bad=c+(replace(self.curr[2],session='current:third',eventful=False,actual_selected=None),)
  self.assertEqual(self.prep(curr=bad,hist=h).status,'refused')
 def test_historical_repair_not_preserve_wrong_logits(self):
  # Historical receipt was correct at prior session; current W itself has
  # drifted. Exact control refuses to freeze incorrect historical logits.
  W=self.W.copy();W[0,0]=-2.;p=self.prep();r=fit_recovery(W,p,eos_id=EOS,cap=100.,exact_historical_control=True);self.assertEqual(r['reason'],'historical_exact_baseline_unqualified')
  r=fit_recovery(W,p,eos_id=EOS,cap=100.);self.assertEqual(r['status'],'content_recovery_pending_earned_eos')
if __name__=='__main__':unittest.main()
