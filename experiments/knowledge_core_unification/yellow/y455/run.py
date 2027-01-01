"""Y455 warmed chemistry g at prospectively observed own-zone event slots.
No extra ticks, no learned g, no semantic/generation claim.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y425.zone_activation import Topology
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y428.routed_resonance import JoinPin,PhysicalMap
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y432.adaptive_cover import Observation as CAL
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan,PacketPin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import choose_pair,unpack
from experiments.knowledge_core_unification.yellow.y448.run import warm_up,current_observation,capture,state,rng,clocks,learned
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
if __package__:
 from .weighted_event import schedule_event,recover_event
else:
 from weighted_event import schedule_event,recover_event
MODES=('adaptive','chemical_frozen','sham')

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--allow-first',action='store_true');a=p.parse_args();seed=a.seed
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 def save(d):a.out.write_text(json.dumps(d,allow_nan=False))
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos))
  except ValueError as ex:save(dict(seed=seed,preflight_refused=str(ex),physical_ticks=0,planned=4));return
  warm=warm_up(core);baseline=warm['warmed_sha'];baseline_rng=warm['warmed_rng'];obs,pool=current_observation(core,warm['queries'][-1]['frames'][-1],seed,baseline)
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);cal=tuple(CAL(QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient')),m,f'fit-{i}') for i in range(8));mp=PhysicalMap.contiguous();top=Topology('fixed-8-unit-cost',(1,)*8,())
  q0=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-8','patient'));anchor=capture(core,q0,m,'stock',codecs,baseline,baseline_rng);ar=anchor['receipt'];first=ar['frames'][0];h=unpack(ar['cleanup'][0]['q']);h.flags.writeable=False
  neutral_first=not a.allow_first;event=opportunities(ar['frames'])
  if neutral_first:event[0]=False # prospectively reserved control slot; never assume cold mask
  result=dict(seed=seed,baseline=baseline,baseline_rng=baseline_rng,warmup=warm,current_pool=pool,observation_pin=obs.frame_sha,anchor=ar,codecs=[c.__dict__ for c in codecs],pairs=[],neutral_first=neutral_first,anchor_event_mask=opportunities(ar['frames']).tolist(),planned_event_mask=event.tolist(),scope='warmed 32 tick checkpoint; prospective own-column event-qualified branch map; same budget, no additional ticks or learning')
  try:
   mapping=plan(codecs,event,support_version='Y455-warmed-event-factual-facets-neutral0' if neutral_first else 'Y455-warmed-event-factual-facets-full8',method='facet',min_active_facets=4);mapping.verify_trees(trees)
  except ValueError as ex:
   result.update(status='complete',preflight_refused='prospective_event_capacity:'+str(ex),physical_ticks=40,planned=4,warmed_final_sha=state(core),final_warmed_clocks=clocks(core),monitored_learning_unchanged=learned(core)==warm['weight_sha']);save(result);return
  result['map']=dict(map_sha=mapping.map_sha,assignments=mapping.assignments,opportunities=mapping.opportunities);save(result)
  for i in range(8,12):
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));join=JoinPin.capture(h,q,m,mp,top);g=choose_pair(h,q,m,join,mp,top,cal,obs,expected_owner=str(seed),expected_seed=seed,expected_baseline=baseline,expected_tick=obs.tick,budget=8)
   pp=dict(source=q.packet.source_pin,source_index=i,source_field_sha=q.packet.h_sha,source_address=q.address,ingress_sha=join.ingress_sha,adaptive_status=g.adaptive.status,frozen_status=g.frozen.status,adaptive_reason=g.adaptive.reason,frozen_reason=g.frozen.reason,cost_match=g.matched_cost,common_budget=g.common_budget,physical_status=g.physical_status,g_adaptive=g.adaptive.gains,g_frozen=g.frozen.gains,decisions=dict(adaptive=g.adaptive.zones,frozen=g.frozen.zones),runs=[])
   if not (g.matched_cost and g.adaptive.support_complete and g.frozen.support_complete and g.adaptive.status==g.frozen.status=='configured_only' and g.adaptive.zones==g.frozen.zones and g.adaptive.edges==g.frozen.edges):pp['refused']='complete_route_plan_or_cost_mismatch'
   else:
    plans=[];f=q.packet.h().reshape(2,128);qpin=PacketPin.capture(q,m)
    try:
     for mode in MODES:
      gain=g.frozen.gains if mode=='chemical_frozen' else g.adaptive.gains;ds,sc,units=schedule_event(mapping,q,m,qpin,gain,event,sham=mode=='sham',neutral_first=neutral_first);plans.append((mode,gain,ds,sc,units))
     if any(v[-1]!=plans[0][-1] for v in plans[1:]):raise ValueError('planned event slot mass mismatch')
    except ValueError as ex:pp['refused']='weighted_event_schedule:'+str(ex);plans=[]
    for mode,gain,ds,sc,units in plans:
     fn=lambda c,field,mode:(ds,1.)
     run=capture(core,q,m,mode,codecs,baseline,baseline_rng,schedule_fn=fn)
     rr=run.get('receipt');first_match=bool(rr and rr['frames'][0]==first)
     first_input_match=bool(rr and all(rr['rows'][z][0]['raw_input']==ar['rows'][z][0]['raw_input'] for z in range(2)))
     er=recover_event(mapping,trees,rr['rows'],rr['frames'],sc,gain,f) if rr else None
     if q.validate(m)!=q.packet:raise RuntimeError('HKB source changed')
     pp['runs'].append(dict(mode=mode,gain=gain,slot_scales=sc,mass_units=units,first_anchor_match=first_match,first_input_match=first_input_match,event_receipt=er,**run))
   result['pairs'].append(pp);save(result);print(seed,i,pp.get('refused'),[(r['mode'],r['status'],r.get('event_receipt',{}).get('event_complete') if r.get('event_receipt') else None) for r in pp['runs']],flush=True)
  result['warmed_final_sha']=state(core);result['final_warmed_clocks']=clocks(core);result['monitored_learning_unchanged']=learned(core)==warm['weight_sha'];result['status']='complete';save(result)
 finally:core.close()
if __name__=='__main__':main()
