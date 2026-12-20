import unittest
import numpy as np
import torch
from ziwago.scco.availability import AvailabilityReplay,AvailabilityPolicy,Exposure,exposure_by_slot,qualified_choose
from ziwago.scco.functional_credit import PredictionLedger,cold_consolidate
from ziwago.scco.chemistry import Actuation
from test_functional_credit import scout
from test_scco_integration import differences

class AvailabilityTests(unittest.TestCase):
    def test_policy_distinguishes_exposure_expression_contrast(self):
        p=AvailabilityPolicy()
        for e,status in [(Exposure(2,2,2,8),'insufficient_exposure'),(Exposure(10,10,0,10),'insufficient_expression'),(Exposure(10,10,10,0),'insufficient_contrast'),(Exposure(10,10,6,6),'eligible')]:
            self.assertEqual(p.classify(e),status)
        with self.assertRaises(ValueError):AvailabilityPolicy(min_expression=1.1)
    def test_prefix_no_future_and_same_tick_match(self):
        x=np.zeros((5,2),dtype=np.uint8);o=x.copy();q=x.copy();o[0,1]=q[0,1]=1;x[1,1]=x[4,1]=1
        r=[dict(begin=0,prefix_end=2,end=5,target=1)]
        self.assertEqual(exposure_by_slot(x,o,q,r,[1])[1],Exposure(1,1,0,0))
        self.assertEqual(exposure_by_slot(x,o,q,r,[1],last=True)[1],Exposure(0,0,0,0))
        q[3,1]=1
        with self.assertRaises(ValueError):exposure_by_slot(x,o,q,r,[1])
    def test_neutral_sem_preserves_base_and_graph(self):
        m=scout();before=m.snapshot();a=AvailabilityReplay.from_scout(m);b=AvailabilityReplay.from_scout(m);ref,_=cold_consolidate(m,[4,5,6]);n=0
        for t in range(1,25):
            x=np.zeros((2,1,4));x[0,0,0]=t%6==1;x[0,0,2]=t%6==4
            act=Actuation(t,np.full(2,.4),np.ones(2),np.ones(2),np.ones(2),np.full(2,1.08))
            f,o,q=a.observe(x,act);g,p,r=b.observe(x,act,sem_neutral=True)
            self.assertTrue(np.array_equal(f,ref.step(x,act,stream_ids=('org',),learn=False).activity[0]));self.assertTrue(np.array_equal(f[:4],g[:4]));self.assertTrue(np.array_equal(o,p));n+=int(g[4:].sum())
        self.assertGreater(n,0);self.assertEqual(a.graph_digest(),b.graph_digest());self.assertEqual(differences(m.snapshot(),before),[])
    def test_zero_release_is_not_bypassed_in_actual_mode(self):
        m=AvailabilityReplay.from_scout(scout());x=np.ones((2,1,4));z=np.zeros(2);one=np.ones(2)
        for t in range(1,8):
            f,o,q=m.observe(x,Actuation(t,z,one,one,one,one));self.assertFalse(f.any());self.assertFalse(o.any());self.assertFalse(q.any())
    def test_failed_tick_restores_and_rejects_direct_step(self):
        m=AvailabilityReplay.from_scout(scout());before=m.snapshot();ones=np.ones(2);a=Actuation(1,ones,ones,ones,ones,ones)
        with self.assertRaises(ValueError):m.observe(np.ones((2,1,3)),a)
        self.assertEqual(differences(before,m.snapshot()),[])
        self.assertFalse(hasattr(m,'_sem_act'))
        with self.assertRaises(RuntimeError):m.step(np.ones((2,1,4)),a,stream_ids=('org',))
        m.observe(np.ones((2,1,4)),a);self.assertEqual(m.next_tick,2)
    def test_hypothetical_rollback(self):
        m=AvailabilityReplay.from_scout(scout());before=m.snapshot();ones=np.ones(2)
        with m.imagined():m.observe(np.ones((2,1,4)),Actuation(1,ones,ones,ones,ones,ones),sem_neutral=True)
        self.assertEqual(differences(before,m.snapshot()),[])
    def test_deferred_then_eligible_no_target_leak(self):
        torch.set_num_threads(1);l=PredictionLedger(3,2)
        for i in range(60):
            y=i%2;l.commit(i,2*i,np.array([[1,y,1]],dtype=np.uint8));l.resolve(i,2*i+1,y)
        f,v=list(l.receipts)[:30],list(l.receipts)[30:];good={1:Exposure(15,15,15,15),2:Exposure(30,30,30,0)};bad={1:Exposure(15,15,0,30),2:good[2]}
        p=qualified_choose(f,v,1,[1,2],1,2,good,bad);self.assertEqual(p['deferred'],[1,2]);self.assertEqual(p['selected'],[])
        p=qualified_choose(f,v,1,[1,2],1,2,good,good);self.assertEqual(p['selected'],[1]);self.assertEqual(p['deferred'],[2]);self.assertEqual(p['availability'][1]['decision'],'selected')
    def test_invalid_deferred_slots_and_counts_rejected(self):
        l=PredictionLedger(2,2);l.commit(0,0,np.zeros((1,2)));l.resolve(0,1,0);l.commit(1,2,np.zeros((1,2)));l.resolve(1,3,1);f,v=list(l.receipts)[:1],list(l.receipts)[1:]
        for slots,ex in [([5],{5:Exposure(0,0,0,1)}),([1],{1:Exposure(0,1,0,1)})]:
            with self.assertRaises(ValueError):qualified_choose(f,v,1,slots,1,2,ex,ex)
