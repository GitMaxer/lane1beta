"""CPU reduced-organism tests, no corpus or tokenizer files required.
If PyArrow is absent, a test-only import placeholder refuses Parquet access.
Never install/use that placeholder in a production launch.
"""
import importlib.util
import sys
import types
import unittest
import random
import numpy as np
import torch
if importlib.util.find_spec('pyarrow') is None:
    p=types.ModuleType('pyarrow'); p.parquet=types.ModuleType('pyarrow.parquet')
    def unavailable(*a, **k): raise RuntimeError('PyArrow missing: corpus tests unavailable')
    p.parquet.ParquetFile=unavailable
    sys.modules['pyarrow']=p; sys.modules['pyarrow.parquet']=p.parquet
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.son_reflection import SONReflectiveColumn
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.scco import ShadowSession

def reduced(seed=42,zones=3,width=64):
    torch.set_num_threads(1); torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    c=Flat.__new__(Flat); c.seed=seed
    c.moe_cortex=SparselyGatedCorticalMoE(n_columns=zones,neurons_per_column=width,n_in=64,seed=seed)
    c.chemistry=OrganismPhysiology(zones)
    c.son_column=SONReflectiveColumn(width,zones,64,seed=seed+1400)
    c.spiking_language_loop=SpikingLanguageLoop(c.moe_cortex,seed=seed+19)
    c.learning_enabled=True; c._evaluation_depth=0
    c.enable_integrated_organism(); return c

def differences(a,b,path='root',limit=10):
    errors=[]
    def visit(x,y,k):
        if len(errors)>=limit:return
        if type(x)!=type(y):errors.append(k+': type');return
        if isinstance(x,torch.Tensor):
            if x.shape!=y.shape or x.dtype!=y.dtype or not torch.equal(x,y):
                errors.append(k+': tensor')
        elif isinstance(x,np.ndarray):
            if x.dtype!=y.dtype or not np.array_equal(x,y):errors.append(k+': ndarray')
        elif isinstance(x,dict):
            if set(x)!=set(y):errors.append(k+': keys');return
            for key in x:visit(x[key],y[key],k+'.'+str(key))
        elif isinstance(x,(tuple,list)):
            if len(x)!=len(y):errors.append(k+': length');return
            for i,(l,r) in enumerate(zip(x,y)):visit(l,r,k+f'[{i}]')
        elif x!=y:errors.append(k+': value')
    visit(a,b,path);return errors

def schedule(core,session=None,n=80):
    g=torch.Generator().manual_seed(410)
    history=[]
    for i in range(n):
        if i==n//2:core.life.training_active=True
        if i==3*n//4:core.chemistry.request_sleep()
        x=torch.randn(64,generator=g)
        history.append(core.step(x,scco_shadow=session))
    return history,core.export_runtime_state()

class IntegrationTests(unittest.TestCase):
    def test_paired_real_ticks_and_full_snapshot(self):
        a=reduced(); ta,sa=schedule(a)
        b=reduced(); s=ShadowSession(b,capacity=32); tb,sb=schedule(b,s)
        self.assertEqual(differences(ta,tb),[])
        self.assertEqual(differences(sa,sb),[])
        self.assertTrue(s.enabled,s.error);self.assertEqual(s.observed_ticks,80)
        self.assertEqual(s.mesh.next_tick,81);self.assertEqual(len(s.frames),32)
        self.assertGreater(s.input_spikes,0);self.assertGreater(s.output_spikes,0)
        self.assertIn('nrem',s.phase_counts)
        self.assertTrue(all(np.all((f.activity==0)|(f.activity==1)) for f in s.frames))
    def test_multitick_and_bounded_telemetry(self):
        c=reduced();s=ShadowSession(c,capacity=2)
        c.step(torch.ones(64),5,scco_shadow=s)
        self.assertTrue(s.enabled,s.error);self.assertEqual(s.observed_ticks,5)
        self.assertEqual([x['tick'] for x in s.records],[4,5])
    def test_evaluation_isolated(self):
        c=reduced();s=ShadowSession(c);c.step(torch.ones(64),scco_shadow=s)
        before=s.mesh.snapshot(); t=c.chemistry.tick
        with c.evaluation_context():
            with self.assertRaises(RuntimeError):c.step(torch.ones(64),scco_shadow=s)
            self.assertEqual(c.chemistry.tick,t)
            c.step(torch.ones(64),3)
        self.assertEqual(c.chemistry.tick,t)
        self.assertEqual(differences(before,s.mesh.snapshot()),[])
        c.step(torch.ones(64),scco_shadow=s);self.assertFalse(s.enabled)
        self.assertIn("restored",s.error)
        self.assertEqual(s.observed_ticks,1)
        fresh=ShadowSession(c);c.step(torch.ones(64),scco_shadow=fresh)
        self.assertTrue(fresh.enabled,fresh.error)
    def test_gap_disables_shadow_not_host(self):
        c=reduced();s=ShadowSession(c);c.step(scco_shadow=s);c.step();c.step(scco_shadow=s)
        self.assertFalse(s.enabled);self.assertIn('discontinuity',s.error)
        self.assertEqual(c.chemistry.tick,3);self.assertEqual(s.observed_ticks,1)
    def test_cross_owner_rejected_before_tick(self):
        a=reduced();s=ShadowSession(a);b=reduced()
        with self.assertRaises(ValueError):b.step(scco_shadow=s)
        self.assertEqual(b.chemistry.tick,0);self.assertEqual(a.chemistry.tick,0)
    def test_failure_after_shadow_mutation_rolls_back(self):
        a=reduced();a.step(torch.ones(64));sa=a.export_runtime_state()
        b=reduced();s=ShadowSession(b);before=s.mesh.snapshot();original=s.mesh.step
        def fail(*args,**kwargs):original(*args,**kwargs);raise RuntimeError('injected failure')
        s.mesh.step=fail
        b.step(torch.ones(64),scco_shadow=s)
        self.assertEqual(differences(sa,b.export_runtime_state()),[])
        self.assertFalse(s.enabled);self.assertIn('injected failure',s.error)
        self.assertEqual(differences(before,s.mesh.snapshot()),[])
    def test_checkpoint_roundtrip_fresh_session(self):
        c=reduced();s=ShadowSession(c);c.step(torch.ones(64),3,scco_shadow=s)
        snap=c.export_runtime_state();s.invalidate('before checkpoint reload')
        c.step(torch.ones(64),2);c.load_runtime_state(snap,remove_missing_attributes=True)
        fresh=ShadowSession(c);c.step(torch.ones(64),scco_shadow=fresh)
        self.assertTrue(fresh.enabled,fresh.error);self.assertEqual(fresh.records[0]['tick'],4)
    def test_same_clock_reload_retires_session(self):
        c=reduced();s=ShadowSession(c);c.step(torch.ones(64),scco_shadow=s)
        snap=c.export_runtime_state();c.load_runtime_state(snap)
        c.step(torch.ones(64),scco_shadow=s)
        self.assertFalse(s.enabled);self.assertIn("restored",s.error)
        self.assertEqual(s.observed_ticks,1);self.assertEqual(c.chemistry.tick,2)
    def test_nonbinary_rejected_without_state_change(self):
        c=reduced();s=ShadowSession(c);out=c.life.tick(c,torch.ones(64))
        out.zone_event_frames[0].spikes_by_zone[0,0,0]=.5
        before=s.mesh.snapshot();s.observe_committed_tick(c,out)
        self.assertFalse(s.enabled);self.assertIn('binary',s.error)
        self.assertEqual(differences(before,s.mesh.snapshot()),[])
    def test_host_invalid_input_does_not_advance_shadow(self):
        c=reduced();s=ShadowSession(c)
        with self.assertRaises(ValueError):c.step(torch.ones(63),scco_shadow=s)
        self.assertEqual(s.observed_ticks,0);self.assertEqual(c.chemistry.tick,0)
    def test_trace_capture_and_exact_replay(self):
        import tempfile
        from pathlib import Path
        from ziwago.scco.replay import replay_trace
        c=reduced();s=ShadowSession(c,capacity=8,capture_inputs=True)
        c.step(torch.ones(64),8,scco_shadow=s)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"trace.npz";s.export_trace(path)
            self.assertEqual(replay_trace(path),dict(ticks=8,identical_frames=8,exact=True))
            c.step(torch.ones(64),scco_shadow=s);s.export_trace(path)
            with self.assertRaises(ValueError):replay_trace(path)
    def test_shadow_hypothetical_rollback(self):
        c=reduced();s=ShadowSession(c);c.step(torch.ones(64),scco_shadow=s)
        before=s.mesh.snapshot()
        from ziwago.scco.chemistry import Actuation
        z=s.mesh.cfg.zones;p=s.mesh.cfg.populations
        act=Actuation(s.mesh.next_tick,*[np.ones(z) for _ in range(5)])
        with self.assertRaises(RuntimeError):
            with s.mesh.imagined():
                s.mesh.step(np.ones((z,1,p)),act,stream_ids=('organism',))
                raise RuntimeError('hypothetical')
        self.assertEqual(differences(before,s.mesh.snapshot()),[])

if __name__=='__main__':unittest.main()
