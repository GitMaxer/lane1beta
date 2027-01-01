"""Actual sparse positive branch route in original native dendritic input.
Fixed three source-free slow windows, no native decoding or learning claim.
Strict equal planned and realized per-slot dose in correct/sham pairs.
"""
import argparse,json,random,math
from contextlib import ExitStack
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
from dataclasses import asdict
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ..y427.authority import QualifiedPacket
from ..y427.native_adapter import scoped,packed
from ..y431.branch_codec import BranchCodec
from ..y434.calibration import state_hash,clocks,rng_pin
from ..y436.minimax_schedule import PacketPin
from ..y438.dose import quantize
from ..y440.exact import torch_adjust
from ..y448.run import frame,learned
from ..y451.event import opportunities
from .sparse_codec import pair,valid,make_plan,schedule,admit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
PROMPT='Observe the neutral laboratory reference.';SEEDS=(27801,27803,27805);N=24
class DoseRefused(Exception):pass

def trial(core,q,m,codecs,ds,scale,mode):
 p=q.validate(m);base=core.export_runtime_state();pin=state_hash(core);rp=rng_pin();start=clocks(core);frames=[];rows=[[],[]];partial=[];active=False
 try:
  with ExitStack() as st:
   seq=core._prepare_language_sequence;s=core.life.tick
   def seqfn(*a,**kw):
    nonlocal active
    active=True
    try:return seq(*a,**kw)
    finally:active=False
   def step(*a,**kw):
    o=s(*a,**kw);frames.extend(frame(f) for f in o.zone_event_frames);return o
   st.enter_context(scoped(core,'_prepare_language_sequence',seqfn));st.enter_context(scoped(core.life,'tick',step))
   for z,col in enumerate(core.moe_cortex.columns):
    tr=col.dendrite;orig=tr.step;c=codecs[z];c.verify(tr)
    def dstep(*a,_z=z,_t=tr,_orig=orig,_c=c,**kw):
     if not active:raise RuntimeError('outside actual post-CA3 preparation')
     q.validate(m);_c.verify(_t);i=len(rows[_z]);x=a[0] if a else kw['x_in'];delta=x.new_tensor(ds[_z][i]);out,info=torch_adjust(x,delta)
     if info['status']!='exact':partial.append(dict(zone=_z,index=i,reason=info['status']));raise DoseRefused(info['status'])
     y=x+out.reshape(x.shape);r=dict(tick=clocks(core),index=i,raw_input=packed(x),delivered=packed(out),realized=packed(y-x),prior_v=packed(_t.branch_v),dt=float(kw.get('dt',1.)),adjust_status=info)
     o=_orig(y,*a[1:],**kw) if a else _orig(**dict(kw,x_in=y));r['branch_v']=packed(_t.branch_v);rows[_z].append(r);return o
    st.enter_context(scoped(tr,'step',dstep))
   for _ in range(3):core._prepare_language_query(PROMPT,core.compute_stimulus_vec64(core.encode_text(PROMPT)),fast=False,hippocampal_learning_override=False)
  assert len(frames)==N and clocks(core)==(start[0]+N,start[1]+N) and all(len(r)==N for r in rows)
  return dict(status='complete',source=p.source_pin,field_sha=p.h_sha,source_address=q.address,mode=mode,scale=scale,physical_ticks=N,frames=frames,rows=rows,complete=True)
 except DoseRefused:return dict(status='dose_refused',physical_ticks=len(frames),frames=frames,partial=partial,complete=False)
 finally:
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==start

def mass(a):return sum(Fraction(float(x)) for x in np.asarray(a).ravel())

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);out=a.directory/f'{seed}.json';result=dict(seed=seed,physical_ticks=0,attempts=[],status='running')
 def save():out.write_text(json.dumps(result,allow_nan=False,separators=(',',':')))
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];result['valid_physical_branches']=[list(valid(t)) for t in trees];result['stock_full_map']=[True,True]
  for z,t in enumerate(trees):
   try:BranchCodec.fit(t,pos[z])
   except ValueError as ex:result['stock_full_map'][z]=False
  try:cs=pair(trees,pos)
  except ValueError as ex:result.update(status='preflight_refused',reason=str(ex));save();return
  result['codecs']=[asdict(c) for c in cs];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);q0=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-0','patient'));weight=learned(core);base=state_hash(core);z=[np.zeros((N,c.width),dtype='f4') for c in cs];anchor=trial(core,q0,m,cs,z,1.,'stock');result['anchor']=anchor;result['physical_ticks']+=anchor['physical_ticks']
  if anchor['status']!='complete':result['status']='anchor_refused';save();return
  op=opportunities(anchor['frames'],cs[0].physical_k);limited=np.zeros_like(op);need=math.ceil(16/cs[0].k)
  # At least 3 branches per simultaneous simplex (explicitly selected).
  for col in range(2):
   slots=np.flatnonzero(op[:,col].any(1));limited[slots[:need],col]=op[slots[:need],col]
  try:mp=make_plan(cs,trees,limited)
  except ValueError as ex:result.update(status='capacity_refused',reason=str(ex));save();return
  result['map']=dict(map_sha=mp.map_sha,assignments=mp.temporal.assignments,actual_branches=[c.actual_branches for c in cs],selected_event_slots=[np.flatnonzero(limited[:,z].any(1)).tolist() for z in range(2)]);save()
  from ..y437.audit import unpack
  for i in range(4):
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));pin=PacketPin.capture(q,m);ds,s=schedule(mp,trees,q,m,pin,.9);ds=[quantize(v.astype('f4'))[0] for v in ds];sham=[v.copy() for v in ds]
   for z,c in enumerate(cs):
    for t in range(N):
     electrodes=[c.electrodes[b] for p,tt,b in mp.temporal.assignments[z] if tt==t];sham[z][t,electrodes]=ds[z][t,electrodes[::-1]]
   assert all(mass(a)==mass(b) for d,e in zip(ds,sham) for a,b in zip(d,e));rec=dict(source=i,field_sha=q.packet.h_sha,arms=[])
   for mode,d in [('correct',ds),('sham',sham)]:
    run=trial(core,q,m,cs,d,s,mode);result['physical_ticks']+=run['physical_ticks'];ar=dict(mode=mode,run=run)
    if run['status']=='complete':
     assert all(mass(unpack(r['realized']))==mass(v) for rows,vals in zip(run['rows'],d) for r,v in zip(rows,vals));r=admit(mp,trees,q,m,pin,run);ar['receipt']=asdict(r);ar['receipt']['values']=None if r.values is None else r.values.hex()
    rec['arms'].append(ar);assert state_hash(core)==base and learned(core)==weight
   result['attempts'].append(rec);save();print(seed,i,[(x['mode'],x.get('receipt',{}).get('status',x['run']['status'])) for x in rec['arms']],flush=True)
  result['status']='complete';save()
 finally:core.close()
if __name__=='__main__':main()
