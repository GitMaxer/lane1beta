"""Locked CPU cues across cumulative native CPU and CUDA physiology, short
actual trace localizes first physical comparator divergence. No raw traces
published, only per-zone max errors, sign disagreements and hashes.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT
from phase_scan import _actual_tick,_checkpoint,_native_sha
from agn2_native.phys_trace import observe_actual
from blue_contact_native.upstream.native_adapter import array,digest
from mesh_trajectory import mesh_weights
from mesh_replay import MeshTyped

def run(seed,root,columns,neurons,stochastic,ticks):
 if not torch.cuda.is_available():raise RuntimeError('real CUDA unavailable')
 histories={};weights={};source={}
 for device in ('cpu','cuda'):
    rr=root/device;rr.mkdir();q=scaled_owner(seed,rr,columns=columns,neurons=neurons,stochastic=stochastic);src=ExpandedSource(q,seed);keys=[FIT[i%8] for i in range(ticks)];cues={k:src.sensory(k).cpu().clone() for k in keys};source[device]=(src.table_sha,src.cue_sha);q.to(device);orig=src.sensory;src.sensory=lambda k,c=cues,d=device:c[k].to(d);w=_native_sha(q);mw=mesh_weights(q);weights[device]=(w,mw);initial=_checkpoint(q);history=[]
    try:
      with q.evaluation_context(strict_content=True):
        for k in keys:
          a=MeshTyped(q,mode='disabled',seed=seed+2000,contact_budget=32,fraction=.25)
          with observe_actual(q) as diag:r=_actual_tick(q,src,k,'disabled',a,learn=False)
          if not all(c.pyr.v_s.device.type==device and c.w_ff.w_slow.device.type==device for c in q.moe_cortex.columns):raise RuntimeError('device drift')
          history.append((r,diag,a.mesh))
        if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('native weight changed')
      if _checkpoint(q)!=initial:raise RuntimeError('rollback')
      histories[device]=history
    finally:q.close()
 if weights['cpu']!=weights['cuda'] or source['cpu']!=source['cuda']:raise RuntimeError('initial source/W mismatch')
 out=[]
 for (x,d1,m1),(y,d2,m2) in zip(histories['cpu'],histories['cuda'],strict=True):
    if x['sensory_sha']!=y['sensory_sha']:raise RuntimeError('locked source mismatch')
    slots=[]
    for key in sorted(set(d1)&set(d2)):
        u,v=d1[key],d2[key];diff={}
        for name in ('raw_branch','g_tree','g_ampa','g_rec','g_nmda','basal','margin','theta','energy','vd','va','branch_voltage'):
            a,b=u[name],v[name];diff[name]=dict(max_abs=float(np.max(abs(a.astype(float)-b.astype(float)))),bits_changed=int(np.count_nonzero(a!=b)))
        sign=(u['margin']>0)!=(v['margin']>0);em=(u['emitted']!=0)!=(v['emitted']!=0);minmargin=np.minimum(abs(u['margin']),abs(v['margin']))
        slots.append(dict(zone=int(key[1]),diff=diff,sign_disagree=int(sign.sum()),event_disagree=int(em.sum()),max_disagree_margin=float(minmargin[em].max()) if em.any() else 0.,refr_disagree=int(np.count_nonzero(u['refr']!=v['refr'])),down_disagree=int(np.count_nonzero(u['down']!=v['down'])),max_margin_abs=float(np.max(abs(u['margin'].astype(float)-v['margin'].astype(float))))))
    out.append(dict(tick=x['tick'],cue_sha=x['sensory_sha'],same_route=x['active_experts']==y['active_experts'],spike_bits=int(np.count_nonzero(np.asarray(x['spikes'])!=np.asarray(y['spikes']))),spike_counts=[x['spike_count'],y['spike_count']],mesh_l2=float(np.linalg.norm(m1['activity'].astype(float)-m2['activity'].astype(float))),mesh_exact=bool(np.array_equal(m1['activity'],m2['activity'])),slots=slots))
    print('cumulative device',seed,out[-1]['tick'],out[-1]['spike_bits'],max((s['max_margin_abs'] for s in slots),default=0),flush=True)
 return dict(seed=seed,actual_ticks=2*ticks,cpu_ticks=ticks,cuda_ticks=ticks,columns=columns,neurons=neurons,device='paired_cpu_cuda',stochastic=stochastic,torch_version=torch.__version__,cuda_name=torch.cuda.get_device_name(0),source_sha=source['cpu'][0],cue_sha=source['cpu'][1],weight_sha=weights['cpu'][0],rows=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=8);p.add_argument('--neurons',type=int,default=512);p.add_argument('--stochastic',type=int,default=0);p.add_argument('--ticks',type=int,default=8);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,bool(a.stochastic),a.ticks);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
