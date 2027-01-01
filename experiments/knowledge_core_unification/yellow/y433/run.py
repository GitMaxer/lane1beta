"""True native post-CA3 DendriticTree input sidecar, no extra host ticks.
Same lexical query and owner; current HKB packets differ; frozen learning.
A physical source is never inferred from the configured array alone.
"""
import argparse,random,json,math
from contextlib import ExitStack
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world, HOME, FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y427.native_adapter import scoped, packed
from ..y431.branch_codec import BranchCodec
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256

MODES=('stock','temporal','collapsed','sham')
SEEDS=(27611,27613,27617)

def digest(x):return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def schedule(codecs,fields,mode):
 masses=[]
 for c,f in zip(codecs,fields):
  a=np.zeros((c.ticks,c.k));a.flat[:len(c.positions)]=f[list(c.positions)];masses.append(float(np.sum(a/np.asarray(c.gains))))
 scale=.9/sum(masses);ds=[]
 for c,f,m in zip(codecs,fields,masses):
  d=c.schedule(f,m*scale,mode=mode if mode!='stock' else 'temporal')[0] if m else np.zeros((c.ticks,c.width),dtype='f4')
  if mode=='stock':d*=0
  ds.append(d)
 return ds,scale

def run(core,packet,m,mode,codecs,*,prompt='Report the recorded observation.',schedule_fn=schedule,adjust_fn=None):
 p=packet.validate(m);fields=p.h().reshape(2,128);ds,scale=schedule_fn(codecs,fields,mode)
 baseline=core.export_runtime_state();pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate())
 clocks=lambda:(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));start=clocks();rows=[[],[]];frames=[];cleanup=[];active=False
 try:
  with ExitStack() as st:
   seq=core._prepare_language_sequence;step=core._cortical_step;ro=core.dendritic_plateau_readout;clean=ro.clean_up_stimulus_in_ca3_attractor
   def seqfn(*a,**kw):
    nonlocal active
    active=True
    try:return seq(*a,**kw)
    finally:active=False
   def cleanfn(*a,**kw):
    q,info=clean(*a,**kw);cleanup.append(dict(q=packed(a[0]),out=packed(q),idx=int(ro.last_top_pole_idx)));return q,info
   def stepfn(*a,**kw):
    before=clocks();o=step(*a,**kw);after=clocks();ff=o.zone_event_frames
    if after[0]-before[0]!=after[1]-before[1] or len(ff)!=after[0]-before[0]:raise RuntimeError('frame clock mismatch')
    for f in ff:
     ch=f.chemistry;frames.append(dict(tick=int(f.tick_id),active=list(map(int,f.active_zone_ids)),spikes=packed(f.spikes_by_zone),mesh=packed(f.mesh_activity),source=packed(f.mesh_final_source),chem=None if ch is None else dict(phase=ch.phase,global_state={str(k):float(v) for k,v in ch.global_state.items()})))
    return o
   st.enter_context(scoped(core,'_prepare_language_sequence',seqfn));st.enter_context(scoped(core,'_cortical_step',stepfn));st.enter_context(scoped(ro,'clean_up_stimulus_in_ca3_attractor',cleanfn))
   for z,col in enumerate(core.moe_cortex.columns):
    t=col.dendrite;orig=t.step;c=codecs[z];c.verify(t)
    def dstep(*a,_z=z,_t=t,_c=c,_orig=orig,**kw):
     if not active:raise RuntimeError('outside post-CA3 sequence')
     packet.validate(m);_c.verify(_t);i=len(rows[_z]);x=a[0] if a else kw['x_in'];delta=x.new_tensor(ds[_z][i]) if i<_c.ticks else torch.zeros_like(x[0]);adjust_status=None
     if adjust_fn is not None:delta,adjust_status=adjust_fn(x,delta)
     y=x+delta.reshape(x.shape)
     r=dict(tick=clocks(),index=i,raw_input=packed(x),delivered=packed(delta),realized=packed(y-x),adjust_status=adjust_status,prior_v=packed(_t.branch_v),dt=float(kw.get('dt',1.)))
     if a:o=_orig(y,*a[1:],**kw)
     else:o=_orig(**dict(kw,x_in=y))
     r.update(branch_v=packed(_t.branch_v),branch=packed(_t._last_branch_act),plateau=int((_t.plateau>0).sum()),integrated=packed(o));rows[_z].append(r);return o
    st.enter_context(scoped(t,'step',dstep))
   ids=core.encode_text(prompt);q=core.compute_stimulus_vec64(ids);core._prepare_language_query(prompt,q,fast=False,hippocampal_learning_override=False)
  end=clocks();assert end==(start[0]+len(frames),start[1]+len(frames));packet.validate(m)
  return dict(mode=mode,prompt=prompt,scale=scale,source=packet.source_pin if hasattr(packet,'source_pin') else p.source_pin,field_sha=p.h_sha,source_address=list(packet.address),field=fields.ravel().tolist(),physical_ticks=len(frames),cleanup=cleanup,frames=frames,rows=rows,complete=all(len(rr)>=c.ticks for c,rr in zip(codecs,rows)),configured_mass=float(sum(d.astype('f8').sum() for d in ds)),configured_l1=float(sum(np.abs(d.astype('f8')).sum() for d in ds)))
 finally:
  core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2]);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin and clocks()==start

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];codecs=[BranchCodec.fit(t,tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4))) for z,t in enumerate(trees)]
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);out=[]
  for name in sorted(w.states)[:4]:
   packet=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'))
   for mode in MODES:
    r=run(core,packet,m,mode,codecs);out.append(r);print(seed,name,mode,r['physical_ticks'],[len(x) for x in r['rows']],r['complete'],flush=True)
  a.out.write_text(json.dumps(dict(seed=seed,codecs=[c.__dict__ for c in codecs],runs=out,rollback_exact=True,scope='frozen fresh native query prep only; stock CA3 untrained'),allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
