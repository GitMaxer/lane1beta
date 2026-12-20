import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from test_scco_integration import reduced,differences,schedule
from ziwago.scco import AdaptiveConfig,AdaptiveMesh,ShadowSession
from ziwago.scco.core import Config,Edge
from ziwago.scco.chemistry import Actuation
from ziwago.scco.replay import replay_trace

def mesh(**opts):
    a=AdaptiveConfig(**({'level1':4,'level2':2}|opts))
    return AdaptiveMesh(Config(zones=2,sources_per_zone=6,populations=12,refractory_ticks=0),[Edge(i,i,1.35) for i in range(6)],adaptive=a,stream_ids=('a',))

def tick(m,i=None,release=1.,learn=True):
    x=np.zeros((2,1,6),int)
    if i is not None:x[0,0,i]=1
    act=Actuation(m.next_tick,np.full(2,release),*[np.ones(2)]*4)
    return m.step(x,act,stream_ids=('a',),learn=learn).activity[0]

def train(m,n=30):
    for _ in range(n):
        for i in (0,None,1,None,None,None,None,None,2,None,3,None,None,None,None,None):tick(m,i)

def silence(m,n=20):
    for _ in range(n):tick(m,learn=False)

class AdaptiveIntegrationTests(unittest.TestCase):
    def test_two_levels_and_ports(self):
        m=mesh();train(m);g=m.graph()[0]
        self.assertEqual([x['pair'] for x in g if x['level']==0],[[0,1],[2,3]])
        self.assertIn([6,7],[x['pair'] for x in g if x['level']==1]);self.assertGreater(m.report()['streams'][0]['spikes'][1],0)
        self.assertEqual(m.next_tick,480)
    def test_order_and_no_growth_on_evidence_tick(self):
        m=mesh();
        for _ in range(3):
            tick(m,0);tick(m);f=tick(m,1);silence(m,8)
        self.assertEqual(len(m.graph()[0]),1);self.assertEqual(f[6],0)
        tick(m,0,learn=False);tick(m,learn=False);self.assertEqual(tick(m,1,learn=False)[6],1)
        silence(m);tick(m,1,learn=False);tick(m,learn=False);self.assertEqual(tick(m,0,learn=False)[6],0)
    def test_no_tdr_and_no_hierarchy(self):
        m=mesh(tdr=False);train(m);self.assertEqual(m.graph(),[[]])
        m=mesh(hierarchy=False);train(m);self.assertEqual(len(m.graph()[0]),2)
    def test_no_growth_and_chemistry(self):
        m=mesh(grow=False);train(m);self.assertEqual(m.graph(),[[]])
        m=mesh();train(m);silence(m)
        tick(m,0,release=0,learn=False);tick(m,release=0,learn=False);self.assertEqual(tick(m,1,release=0,learn=False).sum(),0)
    def test_budget_and_stable_ids(self):
        m=mesh(level1=1,level2=1);train(m);first=m.graph()[0];train(m);self.assertEqual(first,m.graph()[0]);self.assertGreater(m.banks[0]['blocked'],0)
        self.assertLessEqual(len(m.banks[0]['traces'][0]),m.adaptive.trace_limit)
    def test_rollback_and_exception(self):
        m=mesh();train(m);before=m.snapshot()
        with self.assertRaises(RuntimeError):
            with m.imagined():
                tick(m,1);m.commit_action('a',1);m.outcome('a',1,1);raise RuntimeError('probe')
        self.assertEqual(differences(before,m.snapshot()),[])
        with self.assertRaises(ValueError):
            m.step(np.zeros((1,1,1)),Actuation(m.next_tick,*[np.ones(2)]*5),stream_ids=('a',))
        self.assertEqual(differences(before,m.snapshot()),[])
    def test_delayed_rec_once(self):
        m=mesh();train(m);silence(m);tick(m,0);tick(m);tick(m,1);m.commit_action('a',1)
        old=m.graph()[0][0]['weight'];expected=len(m.banks[0]['pending'][2]);tick(m);tick(m);m.outcome('a',1,1)
        self.assertGreater(m.graph()[0][0]['weight'],old)
        with self.assertRaises(ValueError):m.outcome('a',1,1)
        with self.assertRaises(ValueError):m.commit_action('a',1)
        self.assertEqual(m.banks[0]['updates'],expected)
    def test_fixed_slot_collision_rejected(self):
        with self.assertRaises(ValueError):AdaptiveMesh(Config(zones=2,sources_per_zone=6,populations=12),[Edge(0,6,1)],adaptive=AdaptiveConfig(level1=4,level2=2),stream_ids=('a',))
    def test_host_exact_and_replay(self):
        a=reduced();ta,sa=schedule(a,n=200);b=reduced();s=ShadowSession(b,capacity=200,capture_inputs=True,adaptive=AdaptiveConfig(candidate_limit=512));tb,sb=schedule(b,s,n=200)
        self.assertEqual(differences(ta,tb),[]);self.assertEqual(differences(sa,sb),[]);self.assertTrue(s.enabled,s.error)
        self.assertEqual(s.observed_ticks,200);self.assertGreater(len(s.mesh.graph()[0]),0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'trace.npz';s.export_trace(p);r=replay_trace(p);self.assertTrue(r['exact']);self.assertTrue(r['graph_exact'])
    def test_mid_step_failure_restores_adaptive(self):
        c=reduced();s=ShadowSession(c,adaptive=AdaptiveConfig());c.step(torch.ones(64),10,scco_shadow=s)
        before=s.mesh.snapshot();old=s.mesh._level
        def fail(*a,**k):
            old(*a,**k);raise RuntimeError('injected SEM failure')
        s.mesh._level=fail;c.step(torch.ones(64),scco_shadow=s)
        self.assertFalse(s.enabled);self.assertEqual(c.chemistry.tick,11);self.assertEqual(differences(before,s.mesh.snapshot()),[])
    def test_stream_isolation(self):
        m=AdaptiveMesh(Config(zones=2,sources_per_zone=6,populations=12,refractory_ticks=0),[Edge(i,i,1.35) for i in range(6)],adaptive=AdaptiveConfig(level1=4,level2=2),stream_ids=('a','b'))
        for _ in range(12):
            for i in (0,None,1,None,None,None,None,None):
                x=np.zeros((2,2,6),int)
                if i is not None:x[0,0,i]=1
                m.step(x,Actuation(m.next_tick,*[np.ones(2)]*5),stream_ids=('a','b'))
        self.assertTrue(m.graph()[0]);self.assertEqual(m.graph()[1],[])
