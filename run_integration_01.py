"""Paired CPU benchmark on the real reduced IntegratedOrganism path."""
import json, sys, time, hashlib
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).parent/'tests'))
from test_scco_integration import reduced, differences
from ziwago.scco import ShadowSession
from ziwago.scco.replay import replay_trace
from ziwago.cortex.spiking_language import SpikingLanguageLoop

def run_one(seed,zones,width,n,shadow):
    c=reduced(seed,zones,width)
    s=ShadowSession(c,capacity=n,capture_inputs=True) if shadow else None
    g=torch.Generator().manual_seed(seed+10000)
    active_training=0; phases={}; traces=[]
    start=time.perf_counter()
    for i in range(n):
        if i==n//3:c.life.training_active=True
        if i==2*n//3:c.chemistry.request_sleep()
        x=torch.randn(64,generator=g)
        traces.append(c.step(x,scco_shadow=s))
        phase=c.chemistry.phase
        phases[phase]=phases.get(phase,0)+1
        active_training+=int(c.life.training_active and c.life.last_tick['plasticity_gate']>0)
    elapsed=time.perf_counter()-start
    snap=c.export_runtime_state()
    report=s.report() if s else None
    decoder=None; replay=None
    if s:
        assert s.enabled,s.error
        # Fresh, separate diagnostic decoder: shape check only; no host decoder modification.
        dec=SpikingLanguageLoop(c.moe_cortex,seed=seed+19)
        recent=tuple(SimpleNamespace(tick_id=f.tick_id,mesh_activity=torch.tensor(f.activity.copy(),dtype=torch.float32)) for f in list(s.frames)[-32:])
        feat=dec.cortical_features(SimpleNamespace(zone_event_frames=recent))
        decoder=dict(frames=len(recent),feature_dim=int(feat.numel()),finite=bool(torch.isfinite(feat).all()),
                     ordered_ticks=tuple(dec.last_mesh_vector_tick_ids)==tuple(f.tick_id for f in list(s.frames)[-32:]),
                     host_unchanged=not differences(snap,c.export_runtime_state()))
        assert decoder['finite'] and decoder['ordered_ticks'] and decoder['host_unchanged']
        trace_path=Path(__file__).parent/"results"/f"trace_seed{seed}.npz"
        s.export_trace(trace_path);replay=replay_trace(trace_path)
        assert replay["exact"]
    return snap,traces,dict(seconds=elapsed,training_gate_open_ticks=active_training,phases=phases,shadow=report,decoder_shape_check=decoder,offline_replay=replay)

def run():
    rows=[]
    for seed,z,p,n in [(11,3,64,200),(42,4,128,200),(73,4,256,200)]:
        a,ta,ra=run_one(seed,z,p,n,False);b,tb,rb=run_one(seed,z,p,n,True)
        ds=differences(a,b);dt=differences(ta,tb)
        assert not ds and not dt,(ds,dt)
        assert ra['training_gate_open_ticks']>0
        row=dict(seed=seed,zones=z,populations=p,ticks=n,host_telemetry_exact=True,host_runtime_tree_exact=True,
                 baseline=ra,with_shadow=rb,wall_time_ratio=rb['seconds']/ra['seconds'])
        rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
    root=Path(__file__).parent
    return dict(experiments=rows,paired_ticks=sum(x['ticks'] for x in rows),total_host_ticks=2*sum(x['ticks'] for x in rows),
                torch_version=torch.__version__,source_sha256=hashlib.sha256((root/'ziwago/organism/flat.py').read_bytes()).hexdigest(),
                notes='Reduced CPU constructor via __new__; real life.tick, real chemistry, synthetic sensory vectors; no BPE, dialogue corpus or checkpoint weights. Snapshot equality covers exported fields, not every nonserialized attribute. Wall time single run per configuration.')
if __name__=='__main__':
    r=run();(Path(__file__).parent/'results/integration_01.json').write_text(json.dumps(r,indent=2,ensure_ascii=False))
