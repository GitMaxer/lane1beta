"""True warmed stock checkpoint before matched independent-g branch arms.
32 source-free stock host ticks persist; only matched diagnostic trials rollback.
No learning, labels, generation, or native g update.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y425.zone_activation import Topology
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y428.routed_resonance import JoinPin,PhysicalMap
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y432.adaptive_cover import Observation as CAL
from experiments.knowledge_core_unification.yellow.y433.run import run as native_run
from experiments.knowledge_core_unification.yellow.y442.physio_cover import Observation,choose_pair,unpack,pin
from experiments.knowledge_core_unification.yellow.y440.exact import torch_adjust
from experiments.knowledge_core_unification.yellow.y446.weighted import schedule
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256

PROMPT='Report the recorded observation.'
MODES=('adaptive','chemical_frozen','sham')

def state(core):return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
def rng():
 n=np.random.get_state();return data_sha256((torch.random.get_rng_state(),(n[0],n[1].tolist(),*n[2:]),random.getstate()))
def clocks(core):return (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
def learned(core):
 c=core.moe_cortex.columns;ro=core.dendritic_plateau_readout
 return data_sha256((core.spiking_language_loop.w_projector,ro.w_ca3_attractors,tuple((x.dendrite.w_syn,x.dendrite.w_branch_cascade) for x in c)))

def frame(f):
 ch=f.chemistry
 if ch is None or ch.tick_id!=f.tick_id:raise RuntimeError('missing current chemistry frame')
 return dict(tick=int(f.tick_id),active=list(map(int,f.active_zone_ids)),spikes=packed(f.spikes_by_zone),mesh=packed(f.mesh_activity),source=packed(f.mesh_final_source),chem=dict(phase=ch.phase,global_state={str(k):float(v) for k,v in ch.global_state.items()}),zone_state=packed(ch.zone_state))

def observe(core,fn):
 frames=[];step=core._cortical_step
 def wrapper(*a,**kw):
  o=step(*a,**kw);frames.extend(frame(f) for f in o.zone_event_frames);return o
 with scoped(core,'_cortical_step',wrapper):result=fn()
 return result,frames

def warm_up(core):
 birth=state(core);weights=learned(core);start=clocks(core);rows=[]
 for i in range(4):
  before=clocks(core);pin_before=state(core)
  def query():
   ids=core.encode_text(PROMPT);h=core.compute_stimulus_vec64(ids)
   return core._prepare_language_query(PROMPT,h,fast=False,hippocampal_learning_override=False)
  _,frames=observe(core,query);after=clocks(core)
  if len(frames)!=8 or after!=(before[0]+8,before[1]+8) or [f['tick'] for f in frames]!=list(range(before[0]+1,after[0]+1)):raise RuntimeError('warm-up not exact native eight-slot window')
  if learned(core)!=weights:raise RuntimeError('warm-up unexpectedly changed monitored learned tensors')
  rows.append(dict(query=i,start=before,end=after,before=pin_before,after=state(core),frames=frames))
 if clocks(core)!=(start[0]+32,start[1]+32):raise RuntimeError('warm-up not exactly 32 committed ticks')
 final=state(core)
 if final==birth:raise RuntimeError('warm-up state unexpectedly unchanged')
 return dict(birth_sha=birth,warmed_sha=final,warmed_rng=rng(),weight_sha=weights,physical_ticks=32,queries=rows)

def current_observation(core,last,seed,baseline):
 # Current live pools AFTER actual tick feedback; retain presented frame as
 # separate observed source. Never replay a rolled-back frame as current.
 ch=core.chemistry;a=ch.zone_atp.detach().cpu().double().numpy();d=ch.zone_ado.detach().cpu().double().numpy()
 if a.shape!=(2,) or d.shape!=(2,) or clocks(core)!=(last['tick'],last['tick']):raise RuntimeError('final current pool/tick mismatch')
 g=float(ch.s.ado);sp=unpack(last['spikes']);src=unpack(last['source']);pool=dict(zone_atp=tuple(a.tolist()),zone_ado=tuple(d.tolist()),global_ado=g,atp_mean=float(a.mean()),phase=str(ch.phase),tick=int(ch.tick),presented_zone=last['zone_state'],last_frame_sha=pin(last))
 o=Observation(str(seed),seed,baseline,int(ch.tick),str(ch.phase),float(a.mean()),g,tuple(a.tolist()),tuple(d.tolist()),tuple(sorted(last['active'])),tuple(int(z.sum()) for z in sp),int((src>=0).sum()),pin(pool),'live_zone')
 return o,pool

class DoseRefusal(RuntimeError):pass

def capture(core,q,m,mode,codecs,baseline,baseline_rng,**kw):
 frames=[];adjustments=[];tick=core.life.tick
 def wrapper(*a,**k):
  # Record each returned host tick immediately, even when a later tick in
  # the surrounding multi-tick present fails before producing a window.
  o=tick(*a,**k);frames.extend(frame(f) for f in o.zone_event_frames);return o
 def strict_adjust(x,d):
  out,info=torch_adjust(x,d);info=dict(info,clock=clocks(core))
  if info['status']!='exact':
   info.update(actual_input=packed(x),requested_delta=packed(d));adjustments.append(info);raise DoseRefusal(info['status'])
  adjustments.append(info)
  return out,info
 if mode!='stock':kw['adjust_fn']=strict_adjust
 if state(core)!=baseline or rng()!=baseline_rng:raise RuntimeError('trial did not start warmed checkpoint')
 try:
  with scoped(core.life,'tick',wrapper):r=native_run(core,q,m,mode,codecs,**kw)
 except DoseRefusal as ex:
  if state(core)!=baseline or rng()!=baseline_rng:raise RuntimeError('failed arm did not restore warmed checkpoint')
  return dict(status='dose_refused_before_slot_delivery',reason=str(ex),completed_physical_ticks=len(frames),partial_frames=frames,adjustments=adjustments)
 if state(core)!=baseline or rng()!=baseline_rng or len(frames)!=r['physical_ticks'] or [f['tick'] for f in frames]!=[f['tick'] for f in r['frames']]:raise RuntimeError('trial actual rollback/frame mismatch')
 for f,z in zip(r['frames'],frames):f['zone_state']=z['zone_state']
 return dict(status='complete',completed_physical_ticks=len(frames),receipt=r,adjustments=adjustments)

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 def save(d):a.out.write_text(json.dumps(d,allow_nan=False))
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
  core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:codecs=[BranchCodec.fit(t,p) for t,p in zip(trees,pos)]
  except ValueError as ex:save(dict(seed=seed,preflight_refused=str(ex),physical_ticks=0,planned=4));return
  warm=warm_up(core);baseline=warm['warmed_sha'];baseline_rng=warm['warmed_rng'];obs,pool=current_observation(core,warm['queries'][-1]['frames'][-1],seed,baseline)
  # The warm state remains current; matched stock anchor is a separate rollback
  # comparator from that state, never a substitution of its first-frame chemistry.
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);cal=tuple(CAL(QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient')),m,f'fit-{i}') for i in range(8));mp=PhysicalMap.contiguous();top=Topology('fixed-8-unit-cost',(1,)*8,())
  q0=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-8','patient'));anchor=capture(core,q0,m,'stock',codecs,baseline,baseline_rng)
  if anchor['status']!='complete':raise RuntimeError('warmed stock anchor failure')
  ar=anchor['receipt'];first=ar['frames'][0];h=unpack(ar['cleanup'][0]['q']);h.flags.writeable=False
  result=dict(seed=seed,baseline=baseline,baseline_rng=baseline_rng,warmup=warm,current_pool=pool,observation_pin=obs.frame_sha,anchor=ar,codecs=[c.__dict__ for c in codecs],pairs=[],scope='true 32 committed neutral warm-up ticks, all subsequent trials warmed-state rollback; fixed chemistry g analog delivery only, no learning')
  save(result)
  for i in range(8,12):
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));join=JoinPin.capture(h,q,m,mp,top);g=choose_pair(h,q,m,join,mp,top,cal,obs,expected_owner=str(seed),expected_seed=seed,expected_baseline=baseline,expected_tick=obs.tick,budget=8)
   pp=dict(source=q.packet.source_pin,source_index=i,source_field_sha=q.packet.h_sha,source_address=q.address,ingress_sha=join.ingress_sha,adaptive_status=g.adaptive.status,frozen_status=g.frozen.status,adaptive_reason=g.adaptive.reason,frozen_reason=g.frozen.reason,cost_match=g.matched_cost,common_budget=g.common_budget,physical_status=g.physical_status,g_adaptive=g.adaptive.gains,g_frozen=g.frozen.gains,decisions=dict(adaptive=g.adaptive.zones,frozen=g.frozen.zones),runs=[])
   if not (g.matched_cost and g.adaptive.support_complete and g.frozen.support_complete and g.adaptive.status==g.frozen.status=='configured_only' and g.adaptive.zones==g.frozen.zones and g.adaptive.edges==g.frozen.edges):pp['refused']='complete_route_plan_or_cost_mismatch'
   else:
    plans=[];f=q.packet.h().reshape(2,128)
    try:
     for mode in MODES:
      gain=g.frozen.gains if mode=='chemical_frozen' else g.adaptive.gains;ds,sc,units=schedule(codecs,f,gain,sham=mode=='sham');plans.append((mode,gain,ds,sc,units))
     if any(v[-1]!=plans[0][-1] for v in plans[1:]):raise ValueError('planned slot mass mismatch')
     if any(any(np.any(d[0]) for d in v[2]) for v in plans):raise ValueError('nonzero first slot')
    except ValueError as ex:pp['refused']='weighted_schedule:'+str(ex);plans=[]
    for mode,gain,ds,sc,units in plans:
     fn=lambda c,field,mode:(ds,1.)
     run=capture(core,q,m,mode,codecs,baseline,baseline_rng,schedule_fn=fn)
     rr=run.get('receipt');first_match=bool(rr and rr['frames'][0]==first)
     if q.validate(m)!=q.packet:raise RuntimeError('HKB source changed')
     pp['runs'].append(dict(mode=mode,gain=gain,slot_scales=sc,mass_units=units,first_anchor_match=first_match,**run))
   result['pairs'].append(pp);save(result);print(seed,i,pp.get('refused'),[(r['mode'],r['status']) for r in pp['runs']],flush=True)
  result['warmed_final_sha']=state(core);result['final_warmed_clocks']=clocks(core);result['monitored_learning_unchanged']=learned(core)==warm['weight_sha'];result['status']='complete';save(result)
 finally:core.close()
if __name__=='__main__':main()
