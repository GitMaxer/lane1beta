"""Three-clock matched true-tree versus post-tree native speech panel.

Explicit extra native motor sensory tick in EVERY arm, separately from Y429
2-tick preparation. Production decoder and raw EOS verifier unchanged.
"""
from contextlib import ExitStack
from functools import wraps
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.resonant import make_drive
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
from .calibration import state_hash,rng_pin,clocks
ARMS=('stock3','tree_temporal','tree_sham','tree_collapsed','post3','post_sham3')

def unpk(x):return np.frombuffer(bytes.fromhex(x['data']),dtype=x['dtype']).reshape(x['shape'])

def run(core,case,qualified,memory,seed,arm,*,budget=.9):
 if arm not in ARMS or type(qualified) is not QualifiedPacket:raise ValueError('arm / source')
 if len(core.spiking_language_loop.token_ids)!=50257:raise ValueError('full vocab required')
 packet=qualified.validate(memory);h=packet.h().reshape(2,128);trees=[c.dendrite for c in core.moe_cortex.columns]
 if len(trees)!=2:raise ValueError('two native zones required')
 codecs=[BranchCodec.fit(t,tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4))) for z,t in enumerate(trees)]
 if any(c.ticks!=3 for c in codecs):raise ValueError('fixed 3-clock codec required')
 masses=[]
 for c,f in zip(codecs,h):
  a=np.zeros((c.ticks,c.k));a.flat[:len(c.positions)]=f[list(c.positions)];masses.append(float(np.sum(a/np.asarray(c.gains))))
 scale=budget/sum(masses);branch=[]
 for c,f,m in zip(codecs,h,masses):
  mode={'tree_temporal':'temporal','tree_sham':'sham','tree_collapsed':'collapsed'}.get(arm,'temporal')
  d=c.schedule(f,m*scale,mode=mode)[0] if m>0 else np.zeros((c.ticks,c.width),dtype=np.float32)
  branch.append(d if arm.startswith('tree_') else d*0)
 post=make_drive(packet,[1.,1.],budget/3,sham=arm=='post_sham3') if arm in ('post3','post_sham3') else np.zeros((2,128))
 baseline=state_hash(core);rp=rng_pin();start=clocks(core);rows=[];cleanup=[];columns={};pyrs={};tree_calls={};phase=False;last_x=None
 cols=core.moe_cortex.columns;index={id(c):i for i,c in enumerate(cols)};pi={id(c.pyr):i for i,c in enumerate(cols)};ti={id(t):i for i,t in enumerate(trees)}
 ro=core.dendritic_plateau_readout;C=type(core);R=type(ro);Col=type(cols[0]);P=type(cols[0].pyr);T=type(trees[0])
 clean=R.clean_up_stimulus_in_ca3_attractor;seq=C._prepare_language_sequence;tick=C._single_tick_cortical_step;col=Col.step;pyr=P.step;tree=T.step
 @wraps(clean)
 def cw(self,q,*a,**kw):
  if self is not ro:return clean(self,q,*a,**kw)
  qualified.validate(memory);v,info=clean(self,q,*a,**kw);cleanup.append(dict(raw=packed(q),result=packed(v),idx=int(ro.last_top_pole_idx),admitted=bool(info)));return v,info
 @wraps(seq)
 def sw(self,*a,**kw):
  nonlocal phase
  if self is not core:return seq(self,*a,**kw)
  phase=True
  try:
   result=seq(self,*a,**kw)
   if len(rows)!=2 or last_x is None:raise ValueError('expected precisely 2 stock prep ticks before matched extension')
   # Explicit matched extra native tick, repeated last (motor) afferent.
   o=self._single_tick_cortical_step(last_x,concepts=kw.get('concepts'),hippocampal_learning_override=kw.get('hippocampal_learning_override'))
   if list(o.active_expert_names)!=self.last_cortical_trajectory_trace[-1]:self.last_cortical_trajectory_trace.append(list(o.active_expert_names))
   return result
  finally:phase=False
 @wraps(tick)
 def tw(self,*a,**kw):
  nonlocal last_x
  if self is not core or not phase:return tick(self,*a,**kw)
  qualified.validate(memory);before=clocks(core);columns.clear();pyrs.clear();tree_calls.clear();last_x=a[0].detach().clone();slot=len(rows)
  if slot>=3:raise RuntimeError('branch window overrun')
  o=tick(self,*a,**kw);f=o.zone_event_frames[-1];after=clocks(core);active=list(map(int,f.active_zone_ids))
  if after!=(before[0]+1,before[1]+1) or set(active)!=set(columns) or set(active)!=set(pyrs) or set(active)!=set(tree_calls):raise RuntimeError('native branch clock/route mismatch')
  ch=f.chemistry;chem=None if ch is None else dict(phase=ch.phase,global_state={str(k):float(v) for k,v in ch.global_state.items()})
  rows.append(dict(slot=slot,extra_motor_tick=slot==2,tick=int(f.tick_id),clocks=[before,after],input=packed(a[0]),active=active,columns=dict(columns),pyramidal=dict(pyrs),trees=dict(tree_calls),branch_afferent_mass=sum(x['drive_mass'] for x in tree_calls.values()),post_ampa_mass=sum(x['drive_mass'] for x in columns.values()),spikes=packed(f.spikes_by_zone),mesh=packed(f.mesh_activity),mesh_source=packed(f.mesh_final_source),current_events=int((f.mesh_final_source>=0).sum()),chemistry=chem));return o
 @wraps(col)
 def colw(self,*a,**kw):
  if id(self) not in index or not phase:return col(self,*a,**kw)
  i=index[id(self)];x=a[0] if a else kw['x_ff'];batch=x.shape[0] if x.ndim==2 else 1;d=x.new_tensor(post[i]).reshape(1,-1).expand(batch,-1)
  if i in columns or 'role_vsa_basal_drive' in kw:raise RuntimeError('existing drive')
  columns[i]=dict(drive_mass=float(d.sum()),drive=packed(d))
  if arm in ('post3','post_sham3'):kw['role_vsa_basal_drive']=d
  return col(self,*a,**kw)
 @wraps(tree)
 def treew(self,*a,**kw):
  if id(self) not in ti or not phase:return tree(self,*a,**kw)
  i=ti[id(self)];slot=len(rows);codecs[i].verify(self)
  if i in tree_calls:raise RuntimeError('multiple tree calls')
  x=a[0] if a else kw['x_in'];d=x.new_tensor(branch[i][slot]).reshape(1,-1).expand_as(x);v=x+d if arm.startswith('tree_') else x
  before=packed(self.branch_v);raw=packed(x);presented=packed(v);dt=float(kw.get('dt',1.))
  if a:a=(v,*a[1:])
  else:kw['x_in']=v
  o=tree(self,*a,**kw)
  tree_calls[i]=dict(drive_mass=float(d.sum()),drive=packed(d),raw=raw,presented=presented,before=before,after=packed(self.branch_v),branch=packed(self._last_branch_act),tree_conductance=packed(o),plateau=int((self.plateau>0).sum()),dt=dt);return o
 @wraps(pyr)
 def pw(self,*a,**kw):
  if id(self) not in pi or not phase:return pyr(self,*a,**kw)
  i=pi[id(self)];basal=a[0] if a else kw['g_ampa'];refr=packed(self.refr);o=pyr(self,*a,**kw);pyrs[i]=dict(basal=packed(basal),v_d=packed(o.v_d),v_a=packed(o.v_a),spikes=packed(o.s),refr_before=refr);return o
 try:
  with ExitStack() as st:
   for Ty,name,fn in ((R,'clean_up_stimulus_in_ca3_attractor',cw),(C,'_prepare_language_sequence',sw),(C,'_single_tick_cortical_step',tw),(Col,'step',colw),(P,'step',pw),(T,'step',treew)):st.enter_context(scoped(Ty,name,fn))
   outcome=run_native_generation_probe(core,[case],max_tokens=3,max_physical_ticks=500,max_seconds=180.,release_adaptation=False)
  qualified.validate(memory)
  if len(rows)!=3 or clocks(core)!=start or state_hash(core)!=baseline or rng_pin()!=rp:raise RuntimeError('3-clock transaction rollback/coverage')
  recovered=[]
  for z,c in enumerate(codecs):
   if any(z not in r['trees'] for r in rows):recovered.append(dict(zone=z,status='missing_native_route'));continue
   rr=[r['trees'][z] for r in rows]
   if len({r['dt'] for r in rr})!=1:raise RuntimeError('variable native dt')
   try:vals=c.recover(trees[z],[unpk(r['before'])[0] for r in rr],[unpk(r['after'])[0] for r in rr],[unpk(r['raw'])[0] for r in rr],rr[0]['dt'],scale)
   except ValueError as exc:recovered.append(dict(zone=z,status='inverse_refused',reason=str(exc)));continue
   recovered.append(dict(zone=z,status='forensic_only',max_error=float(np.max(abs(vals-h[z]))),recovered=vals.tolist()))
  return dict(arm=arm,seed=seed,source_pin=packet.source_pin,h_sha=packet.h_sha,source_address=list(qualified.address),source_owner=qualified.owner,memory_generation=qualified.generation,source_pins=qualified.pins,field_mask=qualified.field_mask,baseline_sha=baseline,rng_sha=rp,start=start,end=(start[0]+3,start[1]+3),physical_ticks=3,generation_physical_ticks=outcome['physical_ticks'],rollback_exact=True,cleanup=cleanup,codecs=[dict(map_sha=c.map_sha,electrodes=c.electrodes,gains=c.gains,positions=c.positions) for c in codecs],budget=budget,field_scale=scale,forensic=recovered,rows=rows,generation=outcome)
 finally:
  if clocks(core)!=start or state_hash(core)!=baseline:raise RuntimeError('branch native transaction did not roll back')
