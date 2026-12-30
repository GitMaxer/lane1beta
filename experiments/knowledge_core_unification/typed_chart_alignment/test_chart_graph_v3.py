import dataclasses,unittest
import numpy as np
from chart_graph_v3 import Graph,make_graph,SEEDS,CYCLE,S,latent,sensor,orth
class GraphContracts(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(9001);self.g=Graph()
        self.R=np.stack([orth(self.rng)for _ in range(3)])
    def tape(self,u,v,n):
        z=latent(self.rng,n);return sensor(z,self.R[u],self.rng),sensor(z,self.R[v],self.rng)
    def edge(self,u=0,v=1,p='a'):
        return self.g.observe(u,v,self.tape(u,v,32),self.tape(u,v,16),tuple(f'{p}/fit/{i}'for i in range(32)),tuple(f'{p}/cal/{i}'for i in range(16)))
    def test_group_replay_no_mutation(self):
        a=self.edge();r=self.g.solve('sync');ep=self.g.epoch
        with self.assertRaisesRegex(ValueError,'source group replay'):self.edge(0,2,'a')
        self.assertEqual(self.g.epoch,ep);self.assertTrue(self.g.current(r))
    def test_exact_issue_copy_and_foreign_receipt(self):
        a=self.edge();r=self.g.solve('sync')
        self.assertFalse(self.g.current(dataclasses.replace(r)))
        with self.assertRaises(ValueError):self.g.revoke(dataclasses.replace(a))
        self.assertTrue(self.g.current(r))
        self.g.revoke(a);self.assertFalse(self.g.current(r))
    def test_immutable_calibration_map(self):
        a=self.edge()
        for x in (a.map,a.cal_x,a.cal_y):
            self.assertFalse(x.flags.writeable)
            with self.assertRaises(ValueError):x[0,0]=0
    def test_route_unknown_and_issuance_bound(self):
        self.edge();r=self.g.solve('sync')
        with self.assertRaises(ValueError):self.g.map(r,8)
        for _ in range(31):self.g.solve('tree')
        with self.assertRaisesRegex(ValueError,'bounded diagnostic issued'):self.g.solve('tree')
        self.assertEqual(len(self.g.issued),32);self.assertTrue(self.g.current(r))
    def test_probe_replay_refusal(self):
        a=self.edge();r=self.g.solve('sync')
        with self.assertRaisesRegex(ValueError,'fresh source groups'):self.g.probe_current(a,self.tape(0,1,16),a.cal_groups)
        self.assertTrue(self.g.current(r))
    def test_global_conflict_refused_and_connected_calibrated(self):
        _,_,g,_,_,_=make_graph(SEEDS[0]);r=g.solve('sync')
        self.assertEqual(r.allowed,tuple(range(8)));self.assertLessEqual(r.worst,CYCLE)
        self.assertTrue(all(c['qualified']for c in r.cal_checks))
        _,_,g,_,_,_=make_graph(SEEDS[0],'conflict');r=g.solve('sync')
        self.assertEqual(r.status,'cycle_conflict');self.assertEqual(r.allowed,())
        self.assertTrue(any(not c['qualified']for c in r.cal_checks))
