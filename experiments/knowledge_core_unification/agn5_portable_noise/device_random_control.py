"""Causal cross-device diagnostic: retain native per-neuron background
Bernoulli law, but share CPU-generated semantic clock/zone random uniforms;
separately stabilize PV binary top-k tie order. Scoped exact column calls only,
never replace native production code, threshold, chemistry or parameters.
Soma stochastic flag disabled, but native background remains active.
"""
from __future__ import annotations
import argparse,json,tempfile,inspect,contextlib,collections
from pathlib import Path
import numpy as np
import torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT
from phase_scan import _actual_tick,_checkpoint,_native_sha
from mesh_replay import MeshTyped
from mesh_trajectory import mesh_weights
from blue_contact_native.upstream.native_adapter import array,digest
from ziwago.core.local_rng import derive_noise_seed
from ziwago.cortex.column import CorticalColumn
from portable_background import sample as portable_sample
MODES=('native','common_bg','stable_pv','both','portable','portable_both')
Topk=collections.namedtuple('Topk','values indices')
@contextlib.contextmanager
def scoped(q,seed,mode):
 if mode not in MODES:raise ValueError('control mode')
 code=inspect.unwrap(CorticalColumn.step).__code__;ids={id(c):i for i,c in enumerate(q.moe_cortex.columns)};bernoulli=torch.bernoulli;topk=torch.Tensor.topk;receipts={}
 def bg(p,*args,**kwargs):
    f=inspect.currentframe().f_back;c=f.f_locals.get('self');z=ids.get(id(c));
    if f.f_code is not code or z is None or f.f_locals.get('bg_rate_per_tick') is not p:return bernoulli(p,*args,**kwargs)
    t=int(q.moe_cortex.global_clock_tick);r=receipts.setdefault((t,z),{});
    if 'background_sha' in r:raise RuntimeError('duplicate intended background draw')
    if mode in ('portable','portable_both'):
        v=portable_sample(p,seed,z,t)
    elif mode in ('common_bg','both'):
        cpu=p.detach().cpu().contiguous();g=torch.Generator(device='cpu').manual_seed(derive_noise_seed(seed,'AGN5-common-background',str(z),str(t)));u=torch.rand(cpu.shape,dtype=torch.float32,generator=g);v=(u<cpu).to(dtype=p.dtype).to(device=p.device)
    else:v=bernoulli(p,*args,**kwargs)
    r.update(background_sha=digest(v),background_count=int((v!=0).sum().item()),rate_sha=digest(p),rate_sum=float(p.detach().double().sum().item()))
    return v
 def pv(x,*args,**kwargs):
    f=inspect.currentframe().f_back;c=f.f_locals.get('self');z=ids.get(id(c))
    if f.f_code is not code or z is None or f.f_locals.get('pyr_s') is not x:return topk(x,*args,**kwargs)
    t=int(q.moe_cortex.global_clock_tick);r=receipts.setdefault((t,z),{});k=int(args[0] if args else kwargs['k']);dim=kwargs.get('dim',args[1] if len(args)>1 else -1)
    if dim!=1:raise RuntimeError('native PV topk ABI')
    if mode in ('stable_pv','both','portable_both'):
        idx=torch.argsort(x,dim=1,descending=True,stable=True)[:,:k];v=Topk(torch.gather(x,1,idx),idx)
    else:v=topk(x,*args,**kwargs)
    r.update(pv_sha=digest(v.indices),pv_input_sha=digest(x),pv_k=k);return v
 torch.bernoulli=bg;torch.Tensor.topk=pv
 try:yield receipts
 finally:torch.bernoulli=bernoulli;torch.Tensor.topk=topk

def run(seed,root,columns,neurons,device,mode,ticks):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);keys=[FIT[i%8] for i in range(ticks)];cues={k:src.sensory(k).cpu().clone() for k in keys};q.to(device);src.sensory=lambda k,c=cues,d=device:c[k].to(d);w=_native_sha(q);mw=mesh_weights(q);initial=_checkpoint(q);history=[]
 try:
    with q.evaluation_context(strict_content=True):
      with scoped(q,seed,mode) as receipts:
        for k in keys:
          a=MeshTyped(q,mode='disabled',seed=seed+2000,contact_budget=32,fraction=.25);r=_actual_tick(q,src,k,'disabled',a,learn=False);t=r['tick'];zones=[]
          for z in r['active_experts']:
            v=receipts[(t,z)];
            if 'background_sha' not in v or 'pv_sha' not in v:raise RuntimeError('missing scoped exact receipt')
            zones.append(dict(zone=int(z),**v))
          if not all(c.pyr.v_s.device.type==device for c in q.moe_cortex.columns):raise RuntimeError('native device changed')
          history.append(dict(tick=t,cue_sha=r['sensory_sha'],active_experts=r['active_experts'],spike_sha=digest(np.asarray(r['spikes'])),spike_count=r['spike_count'],mesh_sha=digest(a.mesh['activity']),final_sha=digest(a.mesh['final']),background_and_pv=zones))
      if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('physical weights changed')
    if _checkpoint(q)!=initial:raise RuntimeError('owner rollback')
    return dict(seed=seed,actual_ticks=len(history),columns=columns,neurons=neurons,device=device,verified_ticks=len(history),mode=mode,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,mesh_weight_sha=list(mw),torch_version=torch.__version__,cuda_name=torch.cuda.get_device_name(0) if device=='cuda' else None,rows=history)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=8);p.add_argument('--neurons',type=int,default=512);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--mode',choices=MODES,default='native');p.add_argument('--ticks',type=int,default=24);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.mode,a.ticks);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))));print(a.seed,a.device,a.mode,r['actual_ticks'],flush=True)
