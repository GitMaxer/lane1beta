import unittest,copy
import numpy as np
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y622.markov import seal_shortlist,verify_shortlist,validate_attempts,admit_committed
class Markov(unittest.TestCase):
 def setUp(self):
  self.panel=stamp(dict(tick=11,safe=[True]*4,requested=[3],status='complete_nominal_proposal_panel',candidates=[dict(zone=z,requested=[3],current_mass_units=10+z,physical_authority=False) for z in range(4)]));self.cur=dict(clock=[10,10],resource=dict(tick=10,sha='r'),owner_sha='o',root_sha='t');self.pr=dict(markov=np.array([.01,.01,.01,.20,.01,.76]),route=np.ones(6)/6,event_mask=np.ones(11)/11,event_marginal=np.zeros(4));self.p=seal_shortlist(self.panel,self.cur,'m',self.pr,2)
 def test_same_primary_before_shadow(self):
  a=seal_shortlist(self.panel,self.cur,'m',self.pr,1);self.assertEqual(a['ordered'],self.p['ordered']);self.assertTrue(verify_shortlist(a,self.panel,self.cur,'m',self.pr,1))
  with self.assertRaises(ValueError):verify_shortlist(a,self.panel,self.cur,'m',self.pr,2)
 def row(self,c,status,ok=False):
  z=c['selected']['zone'];r=dict(zone=z,nomination_sha=c['sha'],status=status)
  if status.startswith('preview'):r.update(candidate_sha='c',proof=stamp(dict(nomination_sha=c['sha'],qualified=ok,candidate_preview_sha='c',physical_authority=False,actual_commit_required=True)))
  return r
 def test_order_and_original_refusal(self):
  a,b=self.p['ordered'];za,zb=a['selected']['zone'],b['selected']['zone'];route=(zb,next(z for z in range(4) if z not in (za,zb)))
  rs=[self.row(a,'route_unavailable'),self.row(b,'preview_qualified',True)];self.assertEqual(validate_attempts(self.p,rs,route),b)
  for wrong in (rs[1:],list(reversed(rs)),rs[:1]):
   with self.assertRaises(ValueError):validate_attempts(self.p,wrong,route)
  with self.assertRaises(ValueError):validate_attempts(self.p,[self.row(a,'preview_qualified',True),self.row(b,'preview_refused')],(za,zb))
 def test_true_no_drive(self):
  a,b=self.p['ordered'];route=tuple(z for z in range(4) if z not in (a['selected']['zone'],b['selected']['zone']));rs=[self.row(a,'route_unavailable'),self.row(b,'route_unavailable')]
  scope=dict(owner_sha='o',root_sha='t',tick=11);raw=dict(receipt=dict(frame=dict(active=route),decision=dict(subset=[]),deliveries=[None]*4,qualified=[False]*4),actual_tonic_units=0,resource=dict(scope=scope));shadow=dict(raw=raw,scope=scope,sha=digest(raw),physical_authority=False)
  self.assertIsNone(admit_committed(self.p,rs,shadow,raw,shadow['sha']))
  with self.assertRaises(ValueError):admit_committed(self.p,rs,shadow,{**raw,'actual_tonic_units':1},shadow['sha'])
if __name__=='__main__':unittest.main()
