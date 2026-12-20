import json, tempfile, unittest
from pathlib import Path
import numpy as np
import torch
from test_scco_integration import reduced, differences, schedule
from test_adaptive_integration import mesh, tick, train, silence
from ziwago.scco import AdaptiveConfig,AdaptiveMesh,ShadowSession,save_memory,load_memory
from ziwago.scco.core import Config,Edge
from ziwago.scco.selection import SelectionStats
from ziwago.scco.memory_checkpoint import canonical
from ziwago.scco.replay import replay_trace
import hashlib

class SelectiveIntegrationTests(unittest.TestCase):
    def test_stats_causal_and_bounded(self):
        s=SelectionStats.create(8,128)
        for _ in range(24):
            s.observe({0},[1],[(0,1)])
            s.observe(set(),[],[])
        self.assertGreater(s.lift((0,1)),.25)
        self.assertEqual(s.estimate((1,0)),0)
        self.assertEqual(s.sketch.shape,(3,128));self.assertEqual(s.source.shape,(8,))
        for _ in range(128):s.observe(set(),[],[])
        self.assertLess(s.estimate((0,1)),24)
    def test_prediction_learns_and_requires_real_evidence(self):
        m=mesh(selection='predictive',window1=1,min_trials=12,min_lift=.2,sketch_bins=128)
        for _ in range(11):
            tick(m,0);tick(m,1);silence(m,4)
        self.assertFalse(m.graph()[0])
        for _ in range(16):
            tick(m,0);tick(m,1);silence(m,4)
        self.assertEqual([x['pair'] for x in m.graph()[0] if x['level']==0],[[0,1]])
        silence(m);tick(m,0,learn=False);self.assertEqual(tick(m,1,learn=False)[6],1)
    def test_budget_and_frozen_stats(self):
        m=mesh(selection='predictive',candidate_limit=3,sketch_bins=128)
        for t in range(100):tick(m,t%6)
        b=m.banks[0]
        self.assertTrue(all(len(x)<=3 for x in b['candidates']+b['validation']))
        before=[x.updates for x in b['selection']];tick(m,1,learn=False)
        self.assertEqual(before,[x.updates for x in b['selection']])
    def test_selective_rollback(self):
        m=mesh(selection='repeat',candidate_limit=16,sketch_bins=128);train(m,3);before=m.snapshot()
        with m.imagined():train(m,5)
        self.assertEqual(differences(before,m.snapshot()),[])
    def test_invalid_selection(self):
        for opt in ({'selection':'bad'},{'sketch_bins':0},{'min_trials':0},{'min_lift':float('nan')}):
            with self.assertRaises(ValueError):mesh(**opt)
    def test_cold_graph_roundtrip(self):
        m=mesh();train(m);silence(m);tick(m,0);tick(m);tick(m,1);m.commit_action('a',1);m.outcome('a',1,1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'memory.json';save_memory(m,path);fresh=mesh();info=load_memory(fresh,path)
            self.assertEqual(m.graph(),fresh.graph());self.assertEqual(info['graph_digest'],m.graph_digest())
            self.assertEqual(fresh.next_tick,0);self.assertTrue(fresh.imported_memory)
            self.assertTrue(all(c.voltage==c.refractory==c.uses==0 for cs in fresh.banks[0]['contacts'] for c in cs.values()))
            self.assertFalse(fresh.banks[0]['credit']);self.assertEqual(fresh.banks[0]['last_receipt'],-1)
            tick(fresh,0,learn=False);tick(fresh,learn=False);self.assertEqual(tick(fresh,1,learn=False)[6],1)
            with self.assertRaises(ValueError):load_memory(fresh,path)
    def test_checkpoint_config_mismatch(self):
        m=mesh();train(m)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.json';save_memory(m,p);fresh=mesh(selection='repeat')
            before=fresh.snapshot()
            with self.assertRaises(ValueError):load_memory(fresh,p)
            self.assertEqual(differences(before,fresh.snapshot()),[])
    def test_invalid_checksum_and_dependency_atomic(self):
        m=mesh();train(m)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.json';save_memory(m,p);doc=json.loads(p.read_text());doc['payload']['graph'][0][-1]['pair']=[100,101]
            p.write_text(json.dumps(doc));fresh=mesh();before=fresh.snapshot()
            with self.assertRaises(ValueError):load_memory(fresh,p)
            doc['sha256']=hashlib.sha256(canonical(doc['payload'])).hexdigest();p.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):load_memory(fresh,p)
            self.assertEqual(differences(before,fresh.snapshot()),[])
    def test_pending_action_save_rejected(self):
        m=mesh();train(m);m.commit_action('a',1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.json'
            with self.assertRaises(ValueError):save_memory(m,p)
            self.assertFalse(p.exists())
    def test_host_restore_and_fresh_session(self):
        c=reduced(seed=11);a=AdaptiveConfig(candidate_limit=512,selection='repeat',sketch_bins=2048)
        s=ShadowSession(c,capacity=200,capture_inputs=True,adaptive=a);schedule(c,s,n=200);self.assertTrue(s.enabled,s.error);self.assertTrue(s.mesh.graph()[0]);state=c.export_runtime_state()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.json';save_memory(s.mesh,p);c.load_runtime_state(state);fresh=ShadowSession(c,adaptive=a,capture_inputs=True);load_memory(fresh.mesh,p)
            self.assertEqual(s.mesh.graph(),fresh.mesh.graph());self.assertEqual(fresh.mesh.next_tick,c.chemistry.tick+1)
            self.assertEqual(differences(state,c.export_runtime_state()),[])
            c.step(torch.ones(64),scco_shadow=fresh);self.assertTrue(fresh.enabled,fresh.error)
            with self.assertRaises(ValueError):fresh.export_trace(Path(d)/'trace.npz')
    def test_old_trace_compatibility(self):
        root=Path(__file__).resolve().parents[1]
        for name in ('trace_seed11.npz','adaptive_trace_seed11.npz'):
            self.assertTrue(replay_trace(root/'results'/name)['exact'])
