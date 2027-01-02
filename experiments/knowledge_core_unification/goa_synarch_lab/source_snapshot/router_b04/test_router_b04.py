import unittest, unittest.mock
import numpy as np
from l1 import World,Query
from router_b02 import run_observed,context_diagnostics,ood_fit
from router_b03 import shifted_truth,obs_digest
from router_b04 import *
class Tests(unittest.TestCase):
    def test_observation_view_has_no_gold_and_exact_base_parity(self):
        w=World(782,8,16);v=ObservationWorld(w)
        for key in ('gold','truth','drift','settings'):self.assertFalse(hasattr(v,key))
        with self.assertRaises(TypeError):v.observed[0,0,0]=()
        for q in w.queries(24):
            self.assertTrue(np.array_equal(w.prediction(q),v.prediction(q)))
            a,b=run_observed(w,q,16),run_observed(v,q,16)
            self.assertEqual((a.answer,a.kind,a.cert,a.prefix),(b.answer,b.kind,b.cert,b.prefix))
        port=MeasurementPort(Channel(w,w.gold))
        for key in ('_truth','_shared','_shifted','_stale'):self.assertFalse(hasattr(port,key))
        m=port.measure(0,1,0,0);self.assertEqual(port.requests,1)
    def test_channel_repeat_and_paired_availability(self):
        w=World(788,8,16);current,_=shifted_truth(w,'hidden_correlated')
        a=Channel(w,current,False);b=Channel(w,current,True)
        for c in range(4):
            for src in range(4):
                x=a.measure(c,1,0,src);y=a.measure(c,1,0,src);z=b.measure(c,1,0,src)
                self.assertEqual(x,y);self.assertEqual(x.value is None,z.value is None)
                self.assertEqual(x.root,ROOTS[src])
        self.assertEqual(a.requests,32)
    def test_alias_does_not_override_observed_slot(self):
        key=(0,1,0);old={key:(2,(1,))};quality=np.ones((4,4))*.95
        m0=Measurement('a',0,'R0',*key,3);m1=Measurement('b',1,'R0',*key,3)
        m2=Measurement('c',2,'R1',*key,3)
        out=resolve_slot(key,old,{key:[m0,m1]},quality)
        self.assertEqual(out[0],2);self.assertTrue(out[3])
        out=resolve_slot(key,old,{key:[m0,m2]},quality)
        self.assertEqual(out[0],3);self.assertTrue(out[1])
    def test_policy_no_truth_or_channel_internals(self):
        w=World(792,8,16);q=w.queries(10)[0];b=run_observed(w,q,16)
        raw=Channel(w,w.gold)
        class PublicOnly:
            def measure(self,*a):return raw.measure(*a)
        sources={'availability':np.ones((4,4))*.9,'agreement':np.ones((4,4))*.9}
        with unittest.mock.patch.object(World,'truth',side_effect=AssertionError('oracle')):
            p=acquire(w,q,b,PublicOnly(),sources,'active')
        self.assertEqual(len(p.requests),4)
    def test_null_replay_exact_baseline_and_no_write(self):
        w=World(796,8,16);before=obs_digest(w)
        sources={'availability':np.ones((4,4))*.9,'agreement':np.ones((4,4))*.9}
        for q in w.queries(32):
            b=run_observed(w,q,16);a=acquire(w,q,b,Channel(w,w.gold),sources,'active')
            n=acquire(w,q,b,Channel(w,w.gold,null=True),sources,'replay',a.requests)
            self.assertEqual(n.answer,b.answer);self.assertFalse(n.changed);self.assertEqual(n.requests,a.requests)
        self.assertEqual(obs_digest(w),before)
    def test_exact_quota_and_protected(self):
        a=campaign(8,16,24,2,2,2,798)
        b=campaign(8,16,24,2,2,2,798)
        self.assertEqual(a['sha256'],b['sha256'])
        for label in ('current_independent','current_shared','stale_independent','stale_shared','channel_ood','overt_graph_drift'):
            p=a[label]['pooled'];base=p['fixed_refine16']
            for name,v in p.items():
                self.assertEqual(v['simple_exact'],v['simple_queries']);self.assertEqual(v['old_exact'],v['old_queries'])
                if name!='fixed_refine16':self.assertEqual(v['requests'],K*a[label]['counts']['eligible_queries'])
            self.assertEqual(p['null_replay']['correct'],base['correct'])
    def test_proposal_update_requires_complete_measured_chain(self):
        # A conflicting observed step cannot change via one or repeated same-root measurement.
        w=World(804,8,16);q=next(q for q in w.queries(100)if len(q.roles)==2);b=run_observed(w,q,16)
        sources={'availability':np.ones((4,4))*.95,'agreement':np.ones((4,4))*.95}
        p=acquire(w,q,b,Channel(w,w.gold),sources,'active')
        if p.changed:self.assertTrue(p.complete_evidence and p.used_measurements)
if __name__=='__main__':unittest.main()
