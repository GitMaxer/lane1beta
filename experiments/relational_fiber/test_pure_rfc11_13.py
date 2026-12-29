"""Independent non-persistence checks for exact RFC11–13 pure dependency closure."""
import unittest
from unittest.mock import patch
from types import MappingProxyType
import numpy as np
from affordance_audit import make_world,dataset
from planning_audit import learn
from predictive_affordance import AffordanceBank
from mission_foraging import PersistentContextLearner,OutcomeMemory
from experience_acquisition import TicketRiskPlanner
from recurrent_planning import EvidenceLedger,SearchBudget,SearchResult
from event_epistemic import EventTriggeredPlanner,DeferredEventPlanner
from geometric_credit import GeometryCreditPlanner,FiberSnapshot,RoleGeometry,RoleFiber
class PureTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.m,cls.u,cls.fr,cls.bank=learn(18137)
  parts=[dataset(18137,310+100*i,n,'pure-rfc-unit:'+str(i),cls.m,cls.u,cls.fr,cls.bank)[0]for i,n in enumerate((12,6,6))];cls.seed=AffordanceBank.fit(cls.bank,*parts,min_bin=8,min_worlds=2)
 def setUp(self):
  self.c,_,cue,_=make_world(18137,93001,'pure-rfc-unit',self.m,self.u,self.fr,self.bank);L=PersistentContextLearner(self.bank,self.seed);M=OutcomeMemory();self.l=EvidenceLedger(self.c);self.t=L.begin(self.c,self.l,cue);self.s=M.begin(self.t,self.l);self.a,self.z=next((x,p.target)for (x,r),p in self.c.proposals.items()if p.target is not None and p.target!=x)
 def test_disabled_gate_exact(self):
  q=EventTriggeredPlanner(self.c,self.t,self.s,max_events=0);p=TicketRiskPlanner(self.c,self.t);self.assertEqual(q.search(self.l,self.a,self.z,alternatives=1),p.search(self.l,self.a,self.z,alternatives=1));self.assertEqual(q.events,0);self.assertEqual(self.l.version,0)
 def test_deferred_remaining_budget(self):
  q=DeferredEventPlanner(self.c,self.t,self.s);base=SearchResult('no_candidate',(),4,5,6,False,7,False,2);b=SearchBudget(max_steps=4,max_expansions=10,max_generated=20,max_potential_scans=30,max_integration_macs=40)
  with patch.object(TicketRiskPlanner,'search',return_value=base)as p:
   self.assertEqual(q.search(self.l,self.a,self.z,alternatives=1,budget=b),base);self.assertEqual(p.call_count,1)
  self.assertEqual(q.events,0);self.assertEqual(self.l.version,0)
 def test_rfc12_shadow_exact(self):
  f=FiberSnapshot(MappingProxyType({}),MappingProxyType({}),0);p=GeometryCreditPlanner(self.c,self.t,self.s,f,credit=False,route=False,link=False);q=DeferredEventPlanner(self.c,self.t,self.s);self.assertEqual(p.search(self.l,self.a,self.z,alternatives=1),q.search(self.l,self.a,self.z,alternatives=1));self.assertEqual(self.l.version,0)
 def test_directed_role_geometry(self):
  x={'agent':np.array([1.,0.]),'patient':np.array([1.,1.]),'cue':np.array([0.,1.])};pairs=(('agent','cue'),('patient','cue'));a=RoleGeometry.encode(x,pairs);q=np.array([[0.,-1.],[1.,0.]]);b=RoleGeometry.encode({k:v@q for k,v in x.items()},pairs);self.assertEqual(a.address(),b.address());r=RoleFiber.encode('push',x['agent'],x['patient'],x['cue']);s=RoleFiber.encode('push',x['patient'],x['agent'],x['cue']);self.assertNotEqual(r.address,s.address);self.assertAlmostEqual(r.displacement,-s.displacement)
if __name__=='__main__':unittest.main()
