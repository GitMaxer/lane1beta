import unittest, unittest.mock
import numpy as np
from l1 import World,Query
from router_b04 import ObservationWorld,Measurement,MeasurementPort,Channel
from router_b05 import *
class Tests(unittest.TestCase):
    def test_next_action_depends_on_actual_value(self):
        w=ObservationWorld(World(991,8,16));q=Query(1,0,(0,1))
        old={(0,1,0):(2,()),(0,2,1):(3,())}
        sources={'availability':np.ones((4,4))*.95,'agreement':np.ones((4,4))*.9}
        key=(0,2,1);prior={k:.8 for k in old};pilot=np.ones(4)*.9
        agree={key:[Measurement('x',0,'R0',*key,3)]}
        disagree={key:[Measurement('y',0,'R0',*key,4)]}
        a,_,_=path_state(w,q,old,agree,sources['agreement'])
        b,_,_=path_state(w,q,old,disagree,sources['agreement'])
        x=choose_voi(w,q,a,agree,sources,prior,pilot,3,old)
        y=choose_voi(w,q,b,disagree,sources,prior,pilot,3,old)
        self.assertNotEqual(x,y);self.assertEqual(y[0],1);self.assertNotEqual(ROOTS[y[1]],'R0')
    def test_no_truth_in_controller(self):
        w=World(993,8,16);v=ObservationWorld(w);q=w.queries(10)[0];b=run_observed(v,q,16)
        raw=Channel(w,w.gold)
        class PublicOnly:
            def measure(self,*a):return raw.measure(*a)
        sources={'availability':np.ones((4,4))*.95,'agreement':np.ones((4,4))*.9}
        with unittest.mock.patch.object(World,'truth',side_effect=AssertionError('oracle')):
            p=acquire_voi(v,q,b,PublicOnly(),sources,{},np.ones(4)*.9)
        self.assertEqual(len(p.requests),K)
    def test_preplanned_tokens_independent_of_observations(self):
        w=World(997,8,16);v=ObservationWorld(w);q=next(q for q in w.queries(20)if len(q.roles)>1)
        b=run_observed(v,q,16);sources={'availability':np.ones((4,4))*.95,'agreement':np.ones((4,4))*.9}
        tok=template_tokens(v,q,b,sources,{},'frontier_pair')
        a=acquire(v,q,b,MeasurementPort(Channel(w,w.gold)),sources,'replay',tok)
        z=acquire(v,q,b,MeasurementPort(Channel(w,w.gold,null=True)),sources,'replay',tok)
        self.assertEqual(a.requests,z.requests);self.assertEqual(tok,a.requests)
    def test_open_loop_same_first_and_null(self):
        w=World(1001,8,16);v=ObservationWorld(w);sources={'availability':np.ones((4,4))*.95,'agreement':np.ones((4,4))*.9}
        for q in w.queries(24):
            b=run_observed(v,q,16)
            a=acquire_voi(v,q,b,MeasurementPort(Channel(w,w.gold)),sources,{},np.ones(4)*.9,'sequential')
            z=acquire_voi(v,q,b,MeasurementPort(Channel(w,w.gold)),sources,{},np.ones(4)*.9,'open_loop')
            n=acquire(v,q,b,MeasurementPort(Channel(w,w.gold,null=True)),sources,'replay',a.requests)
            self.assertEqual(a.requests[0],z.requests[0]);self.assertEqual(n.answer,b.answer);self.assertFalse(n.changed)
    def test_yoked_suffix_inventory_and_first(self):
        w=World(1003,8,16);v=ObservationWorld(w);qs=w.queries(80);base=[run_observed(v,q,16)for q in qs]
        sources={'availability':np.ones((4,4))*.95,'agreement':np.ones((4,4))*.9}
        eligible=np.asarray([len(q.roles)>1 for q in qs])
        active=[acquire_voi(v,q,b,MeasurementPort(Channel(w,w.gold)),sources,{},np.ones(4)*.9)if eligible[i]else untouched(b)for i,(q,b)in enumerate(zip(qs,base))]
        tok,info=suffix_yoke(qs,base,eligible,active,w.seed,0)
        self.assertEqual(info['eligible'],int(eligible.sum()))
        for i in range(len(qs)):
            if eligible[i]:self.assertEqual(tok[i][0],active[i].requests[0])
    def test_campaign_exact_budget_indistinguishable_and_protected(self):
        a=campaign(8,16,24,2,2,2,1009);b=campaign(8,16,24,2,2,2,1009)
        self.assertEqual(a['sha256'],b['sha256'])
        for label in ('current_independent','current_shared','stale_independent','stale_shared','stale_channel_indistinguishable','channel_ood','overt_graph_drift'):
            p=a[label]['pooled'];base=p['fixed_refine16']
            for name,v in p.items():
                self.assertEqual(v['simple_exact'],v['simple_queries']);self.assertEqual(v['old_exact'],v['old_queries'])
                if name!='fixed_refine16':self.assertEqual(v['requests'],K*a[label]['counts']['eligible_queries'])
            self.assertEqual(p['null_replay']['correct'],base['correct'])
        for s,w in a['current_independent']['worlds'].items():
            z=a['stale_channel_indistinguishable']['worlds'][s]
            self.assertEqual(w['action_hashes'],z['action_hashes']);self.assertEqual(w['observation_hashes'],z['observation_hashes'])
if __name__=='__main__':unittest.main()
