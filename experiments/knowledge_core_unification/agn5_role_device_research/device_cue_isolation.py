"""CPU/GPU localization: freeze CPU-generated actual VSA cues bitwise before
moving the organism, compare with native-device VSA cues and repeat same GPU.
No external labels, new state or altered threshold. Optional deterministic
PyTorch mode is a separate ablation, not assumed to be device equivalence.
"""
from __future__ import annotations
import argparse,json,tempfile,time,statistics,os
from pathlib import Path
import numpy as np
import torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT,HELD
from phase_scan import _checkpoint,_native_sha
from blue_contact_native.upstream.native_adapter import array,digest
from mesh_trajectory import mesh_weights

def run(seed,root,columns,neurons,device,stochastic,telemetry,ticks,cue_mode,deterministic):
 if deterministic:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');torch.use_deterministic_algorithms(True)
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=stochastic);cpu_src=ExpandedSource(q,seed);keys=tuple(FIT[i%8] if i<32 else HELD[(i-32)%8] for i in range(ticks));cpu_cues=[cpu_src.sensory(k).detach().cpu().contiguous().clone() for k in keys];cpu_table=cpu_src.table_sha;cpu_cue=cpu_src.cue_sha;q.to(device);q.set_collect_telemetry(telemetry);src=ExpandedSource(q,seed);native_cues=[src.sensory(k) for k in keys];cues=[x.to(device) for x in cpu_cues] if cue_mode=='cpu_locked' else native_cues;w=_native_sha(q);mw=mesh_weights(q);initial=_checkpoint(q);rows=[]
 def sync():
    if device=='cuda':torch.cuda.synchronize()
 def dev():
    v={str(c.pyr.v_s.device) for c in q.moe_cortex.columns}|{str(c.w_ff.w_slow.device) for c in q.moe_cortex.columns}
    if any(not x.startswith(device) for x in v):raise RuntimeError('device drift')
 try:
    with q.evaluation_context(strict_content=True):
      for i,cue in enumerate(cues):
        dev();clock=int(q.chemistry.tick);sync();t=time.perf_counter_ns();out=q.life.present_fast(q,cue,hippocampal_learning_override=False);sync();elapsed=time.perf_counter_ns()-t;dev();fs=tuple(out.zone_event_frames)
        if len(fs)!=1 or int(q.chemistry.tick)!=clock+1 or int(q.moe_cortex.global_clock_tick)!=clock+1 or int(fs[0].tick_id)!=clock+1:raise RuntimeError('physical clock receipt')
        f=fs[0];sp=array(f.spikes_by_zone);m=array(f.mesh_activity);fin=array(f.mesh_final_source);ref=array(cpu_cues[i]);act=array(cue);native=array(native_cues[i]);err=float(np.max(abs(act-ref)));nerr=float(np.max(abs(native-ref)))
        if cue_mode=='cpu_locked' and not np.array_equal(ref,act):raise RuntimeError('CPU locked cue bitwise mismatch')
        rows.append(dict(tick=clock+1,cue_sha=digest(cue),cpu_cue_sha=digest(ref),cue_max_abs_error=err,native_cue_max_abs_error=nerr,spike_sha=digest(sp),spike_count=int(np.count_nonzero(sp)),mesh_sha=digest(m),mesh_norm=float(np.linalg.norm(m.astype(float))),final_sha=digest(fin),active_experts=list(map(int,out.active_expert_ids)),physical_ns=elapsed))
      if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('weights changed')
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('rollback')
    stable=[r['physical_ns'] for r in rows[min(16,len(rows)//4):]]
    return dict(seed=seed,actual_ticks=len(rows),columns=columns,neurons=neurons,device=device,verified_ticks=len(rows),stochastic=stochastic,telemetry=telemetry,cue_mode=cue_mode,deterministic=deterministic,source_sha=src.table_sha,cue_sha=src.cue_sha,cpu_table_sha=cpu_table,cpu_cue_sha=cpu_cue,weight_sha=w,mesh_weight_sha=list(mw),torch_version=torch.__version__,cuda_name=torch.cuda.get_device_name(0) if device=='cuda' else None,median_ns=statistics.median(stable),p90_ns=float(np.percentile(stable,90)),mean_ns=statistics.mean(stable),max_native_cue_error=max(r['native_cue_max_abs_error'] for r in rows),rows=rows)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=8);p.add_argument('--neurons',type=int,default=512);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--stochastic',type=int,default=0);p.add_argument('--telemetry',type=int,default=0);p.add_argument('--ticks',type=int,default=64);p.add_argument('--cue-mode',choices=('native','cpu_locked'),default='cpu_locked');p.add_argument('--deterministic',type=int,default=0);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,bool(a.stochastic),bool(a.telemetry),a.ticks,a.cue_mode,bool(a.deterministic));a.output.write_text(json.dumps(r,allow_nan=False,indent=2));print(json.dumps({k:r[k] for k in ('seed','actual_ticks','device','cue_mode','deterministic','max_native_cue_error','median_ns')}),flush=True)
