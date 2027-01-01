"""Actual event-aligned physical gain preference from source-disjoint FIT, frozen HELD.
No native learning/default; objective is factual branch reconstruction plus observed chemistry.
"""
import argparse,json,random
from dataclasses import asdict
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y425.zone_activation import Topology,Chemistry
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y428.routed_resonance import JoinPin,PhysicalMap
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y432.adaptive_cover import Observation as CAL,search_cover
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan,PacketPin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack,pin
from experiments.knowledge_core_unification.yellow.y448.run import warm_up,current_observation,capture,state,rng,clocks,learned
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y455.weighted_event import schedule_event,recover_event
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
if __package__:
 from .preference import GAINS,PhysicalScore,Preference,assess,feature
else:
 from preference import GAINS,PhysicalScore,Preference,assess,feature
ARMS=('A','B','A_sham','B_sham')
PROMPTS={'fit':'Report the recorded observation.','held':'Retrieve the recorded observation.'}

def qsum(a):return sum(Fraction(float(v)) for v in a.ravel())

def observations(r):
 zones=[];sp=ev=0;spb=[];meb=[]
 for f in r['frames']:
  z=unpack(f['zone_state']);s=unpack(f['spikes']);src=unpack(f['source']);me=unpack(f['mesh'])
  if z.shape!=(2,3) or not np.isfinite(z).all() or np.any((z[:,:2]<0)|(z[:,:2]>1)) or not np.isin(s,[0,1]).all() or src.dtype.kind not in 'iu':raise ValueError('invalid native observation')
  zones.append(z);sp+=int(s.sum());ev+=int((src>=0).sum());spb.append(s.tobytes());meb.append(me.tobytes())
 a=np.stack(zones).astype(float);return dict(atp_reserve=float(a[:,:,0].mean()),ado_burden=float(a[:,:,1].mean()),load=float(a[:,:,2].mean()),spikes=sp,mesh_events=ev,spike_sha=sha256(b''.join(spb)).hexdigest(),mesh_sha=sha256(b''.join(meb)).hexdigest())

def grade(arms,anchor,mapping,trees,q,memory):
 """Strict trusted-runner actual receipt gate, no signed external data authority."""
 scores=[];masses=[];routes=[];drives=[];exact=[];summaries=[]
 for arm in arms:
  r=arm.get('receipt')
  if arm['status']!='complete' or not r:
   exact.append(False);scores.append(None);summaries.append(dict(mode=arm['mode'],status=arm['status'],completed=arm['completed_physical_ticks']));continue
  if r['field_sha']!=q.packet.h_sha or r['source']!=q.packet.source_pin or tuple(r['source_address'])!=q.address or r['mode']!=arm['mode'] or r['prompt']!=anchor['prompt'] or r['physical_ticks']!=8 or [f['tick'] for f in r['frames']]!=list(range(anchor['frames'][0]['tick'],anchor['frames'][0]['tick']+8)):raise ValueError('actual native source/clock mismatch')
  if not np.array_equal(np.asarray(r['field']).reshape(64,4),q.packet.h()):raise ValueError('actual factual field mismatch')
  expected,sc,units=schedule_event(mapping,q,memory,PacketPin.capture(q,memory),arm['gain'],opportunities(anchor['frames']),sham=arm['mode'].endswith('_sham'),neutral_first=False)
  if tuple(tuple(v) for v in arm['slot_scales'])!=sc or tuple(tuple(v) for v in arm['mass_units'])!=units:raise ValueError('planned gain schedule receipt mismatch')
  er=recover_event(mapping,trees,r['rows'],r['frames'],arm['slot_scales'],arm['gain'],q.packet.h().reshape(2,128));v=observations(r)
  full=bool(er['event_complete'] and er['qualified_slots']==er['total_slots'])
  score=PhysicalScore(er['event_error'],v['atp_reserve'],v['ado_burden'],v['load'],full);scores.append(score)
  first=all(r['rows'][z][0]['raw_input']==anchor['rows'][z][0]['raw_input'] for z in range(2));ok=first;mass=[];drive=[]
  for z,rows in enumerate(r['rows']):
   if len(rows)!=8:raise ValueError('mandatory branch row missing')
   for t,k in enumerate(rows):
    if k['index']!=t or k['tick']!=[r['frames'][t]['tick']]*2:raise ValueError('actual physical branch slot clock mismatch')
    a=unpack(k['delivered']);b=unpack(k['realized']).reshape(a.shape);m=qsum(b);exp=expected[z][t];ok&=bool(k['adjust_status']['status']=='exact' and np.array_equal(a,b) and np.array_equal(a>0,exp>0) and m==qsum(exp)==Fraction(arm['mass_units'][z][t],2**22));mass.append(str(m));drive.append(b.tobytes())
    if np.any(exp):ok&=bool(np.abs(a.view(np.uint32).astype(np.int64)-exp.view(np.uint32).astype(np.int64)).max()<=16)
  exact.append(bool(ok));masses.append(mass);routes.append(tuple(tuple(sorted(f['active'])) for f in r['frames']));drives.append(b''.join(drive));summaries.append(dict(mode=arm['mode'],status='complete',first_input_match=first,exact_realized=bool(ok),dose=mass,drive_sha=sha256(drives[-1]).hexdigest(),event=er,score=asdict(score),**v))
 matched=bool(len(arms)==4 and tuple(a['mode'] for a in arms)==ARMS and len(exact)==4 and all(exact) and len(masses)==4 and all(m==masses[0] for m in masses) and all(t==routes[0] for t in routes))
 distinct=bool(matched and drives[0]!=drives[1]);pp=pin(dict(source=q.packet.source_pin,arms=[dict(mode=a['mode'],status=a['status'],raw_sha=pin(a)) for a in arms]))
 if len(scores)!=4:scores=[None]*4
 result=assess(q.packet.source_pin,pp,*scores,matched=matched,distinct=distinct)
 return result,summaries

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 def save(d):a.out.write_text(json.dumps(d,allow_nan=False))
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos))
  except ValueError as ex:save(dict(seed=seed,preflight_refused=str(ex),physical_ticks=0,planned_fit=4,planned_held=4));return
  warm=warm_up(core);baseline=warm['warmed_sha'];baseline_rng=warm['warmed_rng'];obs,pool=current_observation(core,warm['queries'][-1]['frames'][-1],seed,baseline)
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);qs=[QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient')) for i in range(12)];cal=tuple(CAL(q,m,f'cal-{i}') for i,q in enumerate(qs[:4]));mp=PhysicalMap.contiguous();top=Topology('fixed-8-unit-cost',(1,)*8,())
  controller=Preference([q.packet.source_pin for q in qs[4:8]],[q.packet.source_pin for q in qs[8:12]])
  chem=Chemistry(min(obs.atp_mean,*obs.zone_atp),max(obs.ado_global,*obs.zone_ado));budget=top.full_cost*chem.ceiling()//512
  result=dict(seed=seed,baseline=baseline,baseline_rng=baseline_rng,warmup=warm,current_pool=pool,observation_pin=obs.frame_sha,codecs=[c.__dict__ for c in codecs],fit_sources=[q.packet.source_pin for q in qs[4:8]],held_sources=[q.packet.source_pin for q in qs[8:12]],cal_sources=[q.packet.source_pin for q in qs[:4]],g_options=GAINS,objective=dict(error_target=1e-4,error_difference=5e-5,burden_difference=1e-4,sham_floor=.1),phases={},scope='actual physical FIT preference, frozen HELD evaluation; no language or native learning')
  save(result)
  for phase,indices in (('fit',range(4,8)),('held',range(8,12))):
   if phase=='held':result['frozen_pin']=controller.freeze();result['frozen_weights']=controller.weights;result['fit_updates']=controller.updates
   prompt=PROMPTS[phase];q0=qs[next(iter(indices))];anchor=capture(core,q0,m,'stock',codecs,baseline,baseline_rng,prompt=prompt);ar=anchor['receipt'];h=unpack(ar['cleanup'][0]['q']);h.flags.writeable=False
   event=opportunities(ar['frames']);rec=dict(prompt=prompt,anchor=ar,opportunities=event.tolist(),attempts=[]);result['phases'][phase]=rec
   try:
    if ar['physical_ticks']!=8:raise ValueError('not fixed eight host ticks')
    mapping=plan(codecs,event,support_version='Y460-prospective-event-full8-'+phase,method='facet',min_active_facets=4);mapping.verify_trees(trees);rec['map']=dict(map_sha=mapping.map_sha,assignments=mapping.assignments)
   except ValueError as ex:rec['capacity_refused']=str(ex);mapping=None
   for i in indices:
    q=qs[i];p=q.validate(m);feat=feature(p.h(),obs.zone_atp,obs.zone_ado);pred,logit=controller.predict(feat);before=controller.pin
    pp=dict(source_index=i,source=p.source_pin,source_field_sha=p.h_sha,source_address=q.address,feature=feat.tolist(),prediction=pred,logit=logit,controller_before=before,runs=[])
    if mapping is None or obs.phase!='awake' or budget<8:pp['refused']='physical_capacity_or_safe_full_cover'
    else:
     join=JoinPin.capture(h,q,m,mp,top);cover=search_cover(h,q,m,join,mp,top,cal,chem,budget=budget,permitted_edges=(),max_candidates=64)
     # Forced experimental options use the same complete eight-zone cover;
     # no adaptive ranking tie is reinterpreted as autonomous g authority.
     if not any(c.hypothesis.zones==tuple(range(8)) and c.cost==8 and not c.hypothesis.edges for c in cover.candidates):pp['refused']='full_cover_unavailable'
     else:
      qpin=PacketPin.capture(q,m);plans=[]
      try:
       for j,mode in enumerate(ARMS):
        gain=GAINS[j%2];ds,sc,units=schedule_event(mapping,q,m,qpin,gain,event,sham=j>=2,neutral_first=False);plans.append((mode,gain,ds,sc,units))
       if any(v[-1]!=plans[0][-1] for v in plans[1:]):raise ValueError('planned per-slot/per-zone mass mismatch')
      except ValueError as ex:pp['refused']='weighted_schedule:'+str(ex);plans=[]
      for mode,gain,ds,sc,units in plans:
       fn=lambda c,field,mode:(ds,1.)
       run=capture(core,q,m,mode,codecs,baseline,baseline_rng,schedule_fn=fn,prompt=prompt)
       pp['runs'].append(dict(mode=mode,gain=gain,slot_scales=sc,mass_units=units,**run))
    if pp['runs']:receipt,summaries=grade(pp['runs'],ar,mapping,trees,q,m)
    else:receipt=assess(p.source_pin,pin((phase,p.source_pin,pp.get('refused'))),None,None,None,None,matched=False,distinct=False);summaries=[]
    pp['assessment']=asdict(receipt);pp['summaries']=summaries
    if phase=='fit':controller.update(receipt,feat)
    pp['controller_after']=controller.pin;pp['weights_after']=controller.weights;rec['attempts'].append(pp);save(result);print(seed,phase,i,pp.get('refused'),receipt.reason,receipt.preference,controller.updates,flush=True)
  result['final_controller_pin']=controller.pin;result['final_updates']=controller.updates;result['warmed_final_sha']=state(core);result['final_warmed_clocks']=clocks(core);result['monitored_learning_unchanged']=learned(core)==warm['weight_sha'];result['status']='complete';save(result)
 finally:core.close()
if __name__=='__main__':main()
