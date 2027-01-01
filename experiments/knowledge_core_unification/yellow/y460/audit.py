"""Independent actual physical preference and frozen-held audit; no native inference ticks."""
import argparse,json,random
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack,pin
from experiments.knowledge_core_unification.yellow.y448.audit import verify_warm,check_frame
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
if __package__:
 from .run import grade,PROMPTS,ARMS
 from .preference import Preference,assess,feature,GAINS,ERROR_TARGET
else:
 from run import grade,PROMPTS,ARMS
 from preference import Preference,assess,feature,GAINS,ERROR_TARGET

def audit(file,assets):
 raw=file.read_bytes();x=json.loads(raw);seed=x['seed'];base=dict(seed=seed,raw_sha=sha256(raw).hexdigest(),planned_fit=4,planned_held=4)
 if 'preflight_refused' in x:return dict(base,preflight_refused=x['preflight_refused'],physical_ticks=0)
 if x.get('status')!='complete':raise ValueError('incomplete native physical preference study')
 warm,physical,warm_spikes,warm_events,atp,ado,presented,pool=verify_warm(x)
 if tuple(tuple(v) for v in x['g_options'])!=GAINS:raise ValueError('preregistered gain options changed')
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  trees=[c.dendrite for c in core.moe_cortex.columns];codecs=tuple(BranchCodec.fit(t,tuple(d['positions'])) for t,d in zip(trees,x['codecs']))
  if not all(c.map_sha==d['map_sha'] for c,d in zip(codecs,x['codecs'])):raise ValueError('actual native branch map mismatch')
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);qs=[QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient')) for i in range(12)]
  # Independent raw source identities, not merely distinct revised pins.
  source_ids=[{p[0] for q in qs[i:i+4] for p in q.pins} for i in (0,4,8)]
  if any(source_ids[i]&source_ids[j] for i in range(3) for j in range(i)) or [q.packet.source_pin for q in qs[:4]]!=x['cal_sources'] or [q.packet.source_pin for q in qs[4:8]]!=x['fit_sources'] or [q.packet.source_pin for q in qs[8:12]]!=x['held_sources']:raise ValueError('source cohort leakage')
  controller=Preference(x['fit_sources'],x['held_sources']);records={}
  for phase,indices in (('fit',range(4,8)),('held',range(8,12))):
   if phase=='held':
    frozen=controller.freeze()
    if frozen!=x['frozen_pin'] or controller.updates!=x['fit_updates'] or list(controller.weights)!=x['frozen_weights']:raise ValueError('FIT controller/frozen pin mismatch')
   rec=x['phases'][phase];anchor=rec['anchor'];physical+=anchor['physical_ticks']
   if rec['prompt']!=PROMPTS[phase] or anchor['prompt']!=PROMPTS[phase] or anchor['physical_ticks']!=8 or [f['tick'] for f in anchor['frames']]!=list(range(33,41)):raise ValueError('phase anchor wording/clock mismatch')
   for f in anchor['frames']:check_frame(f)
   for rows in anchor['rows']:
    if len(rows)!=8 or any(np.any(unpack(v['delivered'])) or np.any(unpack(v['realized'])) for v in rows):raise ValueError('stock anchor carried drive')
   event=opportunities(anchor['frames'])
   if event.tolist()!=rec['opportunities']:raise ValueError('actual anchor opportunity receipt mismatch')
   try:mapping=plan(codecs,event,support_version='Y460-prospective-event-full8-'+phase,method='facet',min_active_facets=4)
   except ValueError:
    if 'capacity_refused' not in rec:raise
    mapping=None
   if mapping is not None and (rec['map']['map_sha']!=mapping.map_sha or rec['map']['assignments']!=[[list(v) for v in rr] for rr in mapping.assignments]):raise ValueError('actual prospective map mismatch')
   if len(rec['attempts'])!=4 or {p['source_index'] for p in rec['attempts']}!=set(indices):raise ValueError('planned source attempt absent')
   out=[]
   for pp in rec['attempts']:
    q=qs[pp['source_index']];p=q.validate(m);feat=feature(p.h(),atp,ado);pred,logit=controller.predict(feat)
    if (p.source_pin,p.h_sha)!=(pp['source'],pp['source_field_sha']) or pp['source_address']!=list(q.address) or not np.array_equal(feat,pp['feature']) or pred!=pp['prediction'] or logit!=pp['logit'] or controller.pin!=pp['controller_before']:raise ValueError('actual feature or pre-evaluation choice changed')
    partial=[]
    for arm in pp['runs']:
     physical+=arm['completed_physical_ticks']
     if arm['status']!='complete':
      frames=arm.get('partial_frames',[])
      for f in frames:check_frame(f)
      if [f['tick'] for f in frames]!=list(range(33,33+arm['completed_physical_ticks'])) or len(frames)!=arm['completed_physical_ticks']:raise ValueError('partial actual host clock mismatch')
      fail=arm['adjustments'][-1];_,check=allocate(unpack(fail['actual_input']),unpack(fail['requested_delta']))
      if check['status']!=fail['status'] or check['status']=='exact' or fail['clock']!=[33+len(frames)]*2:raise ValueError('independent exact-dose failure mismatch')
      partial.append(dict(mode=arm['mode'],reason=arm['reason'],completed=len(frames),refusal_clock=fail['clock']))
    if pp['runs']:
     if mapping is None or tuple(a['mode'] for a in pp['runs'])!=ARMS:raise ValueError('unregistered intervention')
     for j,a in enumerate(pp['runs']):
      if tuple(a['gain'])!=GAINS[j%2]:raise ValueError('actual option gain changed')
     receipt,summaries=grade(pp['runs'],anchor,mapping,trees,q,m)
    else:
     if not pp.get('refused'):raise ValueError('silent missing arm')
     receipt=assess(p.source_pin,pin((phase,p.source_pin,pp['refused'])),None,None,None,None,matched=False,distinct=False);summaries=[]
    if asdict(receipt)!=pp['assessment'] or summaries!=pp['summaries']:raise ValueError('actual physical reward receipt mismatch')
    if phase=='fit':controller.update(receipt,feat)
    if controller.pin!=pp['controller_after'] or list(controller.weights)!=pp['weights_after']:raise ValueError('independent controller transaction mismatch')
    contrast=None
    if receipt.matched:
     aa,bb=pp['runs'][0]['receipt'],pp['runs'][1]['receipt'];diff=[abs(unpack(i['realized']).astype(float)-unpack(j['realized']).astype(float)) for a,b in zip(aa['rows'],bb['rows']) for i,j in zip(a,b)]
     contrast=dict(max_coordinate_delta=max(float(v.max()) for v in diff),total_l1=sum(float(v.sum()) for v in diff))
    out.append(dict(source=p.source_pin,source_index=pp['source_index'],prediction=pred,logit=logit,refused=pp.get('refused'),assessment=asdict(receipt),arms=summaries,partial=partial,realized_gain_contrast=contrast))
   records[phase]=dict(planned=4,prompt=rec['prompt'],anchor_slots=[list(map(int,np.flatnonzero(event[:,z,:].any(1)))) for z in range(2)],capacity_refused=rec.get('capacity_refused'),attempts=out)
  if controller.pin!=x['final_controller_pin'] or controller.updates!=x['final_updates'] or controller.pin!=x['frozen_pin']:raise ValueError('held evaluation mutated controller')
  held=records['held']['attempts'];correct=sum(r['assessment']['informative'] and r['prediction']==r['assessment']['preference'] for r in held);wrong=sum(r['assessment']['informative'] and r['prediction']!=0 and r['prediction']!=r['assessment']['preference'] for r in held)
  return dict(base,physical_ticks=physical,warmed_baseline=x['baseline'],current_atp=atp.tolist(),current_ado=ado.tolist(),fit_updates=controller.updates,fit_pin=x['frozen_pin'],held_pin=controller.pin,held_correct_all_attempt=correct,held_wrong=wrong,held_abstained=sum(r['prediction']==0 for r in held),held_generalization_claim=False if not controller.updates or correct!=4 or wrong else True,phases=records)
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();torch.set_num_threads(1)
 out=[audit(f,a.assets) for f in a.inputs];a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
