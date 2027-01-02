"""Direct native integrated device throughput (no per-case checkpoint forks,
no trace instrumentation or AGN perturbation in timed interval). Same physical
clock, source cue, native W and collected authoritative event receipts.
This samples stock native physical compute, not training/generation speed.
"""
from __future__ import annotations
import argparse,json,tempfile,time,statistics
from pathlib import Path
import numpy as np
import torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT,HELD
from phase_scan import _checkpoint,_native_sha
from blue_contact_native.upstream.native_adapter import array,digest
from mesh_trajectory import mesh_weights

def run(seed,root,columns,neurons,device,stochastic,telemetry,ticks):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=stochastic);q.to(device);q.set_collect_telemetry(telemetry);src=ExpandedSource(q,seed);w=_native_sha(q);mw=mesh_weights(q);initial=_checkpoint(q);rows=[];keys=tuple(FIT[i%8] if i<32 else HELD[(i-32)%8] for i in range(ticks));cues=[src.sensory(k) for k in keys]
 def sync():
    if device=='cuda':torch.cuda.synchronize()
 def verify_device():
    v={str(c.pyr.v_s.device) for c in q.moe_cortex.columns};w={str(c.w_ff.w_slow.device) for c in q.moe_cortex.columns}
    if any(not x.startswith(device) for x in v|w):raise RuntimeError('native device changed')
 try:
    with q.evaluation_context(strict_content=True):
      for i,cue in enumerate(cues):
        verify_device();clock=int(q.chemistry.tick);sync();t=time.perf_counter_ns();out=q.life.present_fast(q,cue,hippocampal_learning_override=False);sync();elapsed=time.perf_counter_ns()-t;verify_device()
        fs=tuple(out.zone_event_frames)
        if len(fs)!=1 or int(q.chemistry.tick)!=clock+1 or int(q.moe_cortex.global_clock_tick)!=clock+1 or int(fs[0].tick_id)!=clock+1:raise RuntimeError('physical clock receipt')
        f=fs[0];sp=array(f.spikes_by_zone);m=array(f.mesh_activity);fin=array(f.mesh_final_source)
        rows.append(dict(tick=clock+1,cue_sha=digest(cue),spike_sha=digest(sp),spike_count=int(np.count_nonzero(sp)),mesh_sha=digest(m),mesh_norm=float(np.linalg.norm(m.astype(float))),final_sha=digest(fin),active_experts=list(map(int,out.active_expert_ids)),physical_ns=elapsed))
      if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('physical weights changed')
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('owner rollback')
    stable=[r['physical_ns'] for r in rows[min(16,len(rows)//4):]]
    return dict(seed=seed,actual_ticks=len(rows),columns=columns,neurons=neurons,device=device,verified_ticks=len(rows),stochastic=stochastic,telemetry=telemetry,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,mesh_weight_sha=list(mw),torch_version=torch.__version__,cuda_name=torch.cuda.get_device_name(0) if device=='cuda' else None,median_ns=statistics.median(stable),p90_ns=float(np.percentile(stable,90)),mean_ns=statistics.mean(stable),rows=rows)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=8);p.add_argument('--neurons',type=int,default=512);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--stochastic',type=int,default=0);p.add_argument('--telemetry',type=int,default=1);p.add_argument('--ticks',type=int,default=64);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,bool(a.stochastic),bool(a.telemetry),a.ticks);a.output.write_text(json.dumps(r,allow_nan=False,indent=2));print(json.dumps({k:r[k] for k in ('seed','actual_ticks','device','telemetry','median_ns','p90_ns','mean_ns')}),flush=True)
