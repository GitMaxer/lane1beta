"""Actual native SLL writer with tiny existing synthetic cortical fixture; no Flat owner."""
import sys,unittest,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]
sys.path[:0]=[str(REPO),str(REPO/'tests'),str(HERE.parent/'next_native')]
import torch
from compact_v7 import compact_inventory
from acquisition_v12 import *
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_update_projector
from ziwago.organism.trainer_handoff import data_sha256
import ast
from types import SimpleNamespace
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot
fixture_path=REPO/'tests/test_mesh_vector_contract_v3.py'
fixture_nodes=[n for n in ast.parse(fixture_path.read_text()).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))and n.name in ('_FakeDendrite','_FakeColumn','_FakeMesh','_FakeMoE','_out')]
assert len(fixture_nodes)==5
exec(compile(ast.Module(body=fixture_nodes,type_ignores=[]),str(fixture_path),'exec'))
torch.set_num_threads(1)
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srcs=tuple(s for s in compact_inventory('badge')if s.split in ('fit','cal'))
    def test_native_passive_predict_learn_exact(self):
        def create():
            l=SpikingLanguageLoop(_FakeMoE(),seed=13,learning_rate=.2);l.ensure_tokens([101,102])
            o=_out();o.language_onset=True
            for f in o.zone_event_frames:f.active_zone_ids=(0,)
            return l,o
        l,o=create();l.predict(o,l.token_ids);baseline=l.learn(o,102,l.token_ids)
        r,p=create();s=self.srcs[0]
        with AcquisitionScope(r,'stock_observe',{'L':s})as scope:
            scope.prepared(s,(101,102));r.predict(p,r.token_ids)
            with scope.teacher(p,102,0,'L',1.):
                obs=r.learn(p,102,r.token_ids);scope.result(obs)
        self.assertEqual(obs,baseline)
        self.assertEqual(data_sha256(l.export_state_dict()),data_sha256(r.export_state_dict()))
        self.assertEqual(scope.rows[0]['delta_certificate']['expected_after'],scope.rows[0]['w_after'])
        self.assertEqual(scope.rows[0]['candidate_status'],'passive_exact_stock')
        self.assertNotIn('_learn_token',vars(r))
    def test_actual_sgd_tiled_delta(self):
        g=torch.Generator().manual_seed(74);w=torch.randn(11,50257,generator=g)*.01;u=torch.randn(11,generator=g);e=torch.randn(50257,generator=g)*.00001
        before=w.clone();cert=exact_sgd_expected(w,u,e,.025);raw,actual=_update_projector(w,u,e,.025)
        self.assertEqual(cert['expected_after'],h(w))
        self.assertEqual(cert['rounded_delta_sha'],h(w-before))
        self.assertEqual(cert['rounded_norm'],actual)
    def test_protected_tangent_norm_angle(self):
        rng=np.random.default_rng(42);x=rng.normal(size=516);p=rng.normal(size=(516,8));axis=rng.normal(size=516);g=rng.normal(size=516)
        a,ok,rec=tangent_rotation(x,g,.15,p,axis);b,ok2,rec2=tangent_rotation(x,rng.normal(size=516),.15,p,axis)
        self.assertTrue(ok and ok2);self.assertAlmostEqual(np.linalg.norm(x),np.linalg.norm(a),places=10)
        self.assertLess(np.linalg.norm(p.T@(a-x)),1e-10);self.assertLess(abs(axis@(a-x)),1e-10)
        self.assertAlmostEqual(rec['global_angle'],rec2['global_angle'],places=12)
        self.assertFalse(tangent_rotation(x,x,.15,x[:,None],axis)[1])
    def test_fit_cal_negative_unknown_refused(self):
        m=ResidualModel(self.srcs,seed=3601,dim=64);rng=np.random.default_rng(3587)
        J=[]
        for s in self.srcs:
            t=unit(rng.normal(size=64));f=unit(rng.normal(size=64));J.append(Join(s,0,t.astype('<f4').tobytes(),f.astype('<f4').tobytes(),s.digest,s.digest))
        r=m.fit(J);self.assertFalse(r['qualified'])
        x=rng.normal(size=64);p=m.propose(self.srcs[0],0,x);self.assertTrue(np.array_equal(p.candidate,x));self.assertTrue(np.array_equal(p.sham,x))
    def test_fit_cal_constructive_source_law(self):
        m=ResidualModel(self.srcs,seed=3601,dim=64);J=[]
        for s in self.srcs:
            t=np.eye(64)[0]
            role=parse(s.raw).query_marker.text(s.raw)
            guide=np.eye(64)[1]*.25 + np.eye(64)[2]*(1 if role=='sender' else -1)
            f,ok,_=tangent_rotation(t,guide,.15)
            self.assertTrue(ok)
            J.append(Join(s,0,t.astype('<f4').tobytes(),f.astype('<f4').tobytes(),s.digest,s.digest))
        r=m.fit(J);print('constructive gate',r['groups'])
        self.assertTrue(r['qualified'])
        p=m.propose(self.srcs[0],0,np.eye(64)[0]);self.assertEqual(p.status,'qualified_source_residual')
        self.assertAlmostEqual(np.linalg.norm(p.candidate),np.linalg.norm(p.sham),places=12)
        self.assertAlmostEqual(np.eye(64)[0]@p.candidate,np.eye(64)[0]@p.sham,places=12)
        self.assertEqual(m.propose(self.srcs[0],1,np.eye(64)[0]).status,'no_same_history_support_stock')
        hsrc=next(s for s in compact_inventory('badge')if s.split=='heldout')
        self.assertEqual(m.propose(hsrc,0,np.eye(64)[0]).status,'unknown_or_eval_source_stock')
    def test_native_candidate_matched_and_eventless(self):
        src=self.srcs[0];m=ResidualModel(self.srcs,seed=3601,dim=516);J=[]
        for s in self.srcs:
            t=np.eye(516)[0];guide=np.eye(516)[1]*.25 + np.eye(516)[2]*(1 if parse(s.raw).query_marker.text(s.raw)=='sender'else -1)
            f,ok,_=tangent_rotation(t,guide,.15);self.assertTrue(ok)
            J.append(Join(s,0,t.astype('<f4').tobytes(),f.astype('<f4').tobytes(),s.digest,s.digest))
        self.assertTrue(m.fit(J)['qualified'])
        rr=[]
        for mode in ('stock_matched','source_residual','source_deranged'):
            l=SpikingLanguageLoop(_FakeMoE(),seed=13,learning_rate=.2);l.ensure_tokens([101,102])
            o=_out();o.language_onset=True
            for z in o.zone_event_frames:z.active_zone_ids=(0,)
            with AcquisitionScope(l,mode,{'L':src},model=m,cap=.02)as scope:
                scope.prepared(src,(101,102));l.predict(o,l.token_ids)
                with scope.teacher(o,102,0,'L',1.):
                    y=l.learn(o,102,l.token_ids);scope.result(y)
            rr.append(scope.rows[0])
        self.assertEqual(len({r['teacher_read_sha']for r in rr}),1)
        self.assertEqual(len({r['scores_sha']for r in rr}),1)
        self.assertEqual(len({r['write_read_sha']for r in rr}),3)
        self.assertTrue(all(abs(r['actual_delta_norm']-.02)<1e-6 for r in rr))
        self.assertTrue(all(r['delta_certificate']['expected_after']==r['w_after']for r in rr))
        self.assertAlmostEqual(rr[1]['actual_angle'],rr[2]['actual_angle'],places=9)
        l=SpikingLanguageLoop(_FakeMoE(),seed=13);l.ensure_tokens([101,102]);o=_out();o.language_onset=True
        for z in o.zone_event_frames:
            z.active_zone_ids=();z.mesh_winner_zones.fill_(-1);z.mesh_final_source=torch.full((1,32),-2,dtype=torch.long)
        with AcquisitionScope(l,'source_residual',{'L':src},model=m,cap=.02)as scope:
            scope.prepared(src,(101,102));l.predict(o,l.token_ids)
            with scope.teacher(o,102,0,'L',1.):
                y=l.learn(o,102,l.token_ids);scope.result(y)
        self.assertEqual(scope.rows[0]['candidate_status'],'eventless_stock')
        self.assertEqual(scope.rows[0]['w_before'],scope.rows[0]['w_after'])
    def test_fit_reject_held_and_imbalanced(self):
        m=ResidualModel(self.srcs,seed=3601,dim=64);q=np.ones(64,dtype='<f4').tobytes()
        hsrc=next(s for s in compact_inventory('badge')if s.split=='heldout')
        with self.assertRaises((ValueError,RuntimeError)):m.fit([Join(hsrc,0,q,q,hsrc.digest,hsrc.digest)])
        r=m.fit([Join(self.srcs[0],0,q,q,self.srcs[0].digest,self.srcs[0].digest)])
        self.assertFalse(r['qualified'])
if __name__=='__main__':unittest.main()
