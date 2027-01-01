"""Independent exact planned+realized joint per-slot dose / source-field audit."""
import argparse,json,gc
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y478.support_lane import build,coords,admit,transmit as support_transmit
from experiments.knowledge_core_unification.yellow.y467.adapter import total
import math
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y458.chart import transmit
from experiments.knowledge_core_unification.yellow.y475.joint_dose import verify_base,digest,mass,rational
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge
from experiments.knowledge_core_unification.yellow.y467.audit import audit_read
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins
if __package__:
 from .carrier import context_delta,TICKS
 from .joint import prepare_joint,serial,MODES
else:
 from carrier import context_delta,TICKS
 from joint import prepare_joint,serial,MODES

def physical_window(run,start):
 if run['physical_ticks']!=TICKS or len(run['frames'])!=TICKS or [f['tick'] for f in run['frames']]!=list(range(start+1,start+TICKS+1)) or len(run['rows'])!=2 or any(len(z)!=TICKS for z in run['rows']):raise ValueError('fixed8 actual carrier clock/row mismatch')
 sp=ev=0
 for f in run['frames']:
  s=unpack(f['spikes']);src=unpack(f['source']);unpack(f['mesh']);z=unpack(f['zone_state'])
  if s.shape!=(2,1,128) or not np.isin(s,[0,1]).all() or src.dtype.kind not in 'iu' or z.shape!=(2,3):raise ValueError('actual native frame shape')
  sp+=int(s.sum());ev+=int((src>=0).sum())
 for z in run['rows']:
  for i,r in enumerate(z):
   if r['index']!=i or r['tick']!=[start+i+1]*2:raise ValueError('actual carrier branch clock mismatch')
 return sp,ev


def audit(file,assets,native_dir,math_dir):
 raw=file.read_bytes();x=json.loads(raw);seed=x['seed'];base=dict(seed=seed,raw_sha=sha256(raw).hexdigest(),neutral_order=x['neutral_order'])
 if x.get('status')!='complete':raise ValueError('incomplete owner archive')
 if x.get('preflight_refused'):return dict(base,physical_ticks=0,preflight_refused=x['preflight_refused'])
 capfile=native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((native_dir/f'eval_{seed}_chart.json').read_text());w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,assets,w,m)
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns']
  if state_hash(core)!=cap['B_rest_sha'] or data_sha256(D)!=ev['seal']['direct_sha'] or x['D_sha']!=data_sha256(D) or chart.map_sha!=x['source_chart_sha']:raise ValueError('exact B/D/chart reload mismatch')
  set_projector(core,D);dpin=state_hash(core)
  if dpin!=x['D_rest_sha'] or rng_pin()!=x['D_rng_sha']:raise ValueError('sealed D complement mismatch')
  del D,A,pair,cand;gc.collect();bridge=Bridge.fit(chart,lex,m)
  if bridge.sha!=x['bridge_sha']:raise ValueError('bridge hash mismatch')
  start=x['B_clock'][0];trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos))
  if not all(c.map_sha==d['map_sha'] for c,d in zip(codecs,x['codecs'])):raise ValueError('native branch map mismatch')
  anchor=x['anchor'];ar=anchor['run'];physical=anchor['physical_ticks'];physical_window(ar,start)
  for rows in ar['rows']:
   if any(np.any(unpack(v['delivered'])) or np.any(unpack(v['realized'])) for v in rows):raise ValueError('stock carrier anchor sidecar')
  actual=opportunities(ar['frames']);anchor_slots=[list(map(int,np.flatnonzero(actual[:,z].any(1)))) for z in range(2)]
  if actual.tolist()!=x['anchor_opportunities']:raise ValueError('actual anchor opportunities mismatch')
  out=[]
  if len(x['cases'])!=4:raise ValueError('all original held wordings required')
  for pp in x['cases']:
   case=pp['case'];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',case['source'],'patient'));packet=q.validate(m);pin=PacketPin.capture(q,m)
   if (packet.source_pin,packet.h_sha)!=(pp['source_pin'],pp['field_sha']):raise ValueError('actual held source proof mismatch')
   lr=pp['lexical']['read'];l=audit_read(lr,dpin);l.update(raw_margins(lr,core,case));physical+=l['ticks'];expected=[r for r in ev['arms']['direct_margin']['rows'] if r['id']==case['id']];same=[r['scores_sha'] for r in lr['rows']]==[r['scores_sha'] for r in expected]
   if same!=pp['lexical']['same_scores'] or not same or not l['correct']:raise ValueError('exact original lexical baseline not reproduced')
   ref=unpack(pp['lexical']['transport'][0]['stock_pole']);info=dict(case_id=case['id'],source=case['source'],phase=case['phase'],lexical=l,arms=[])
   joint=None;mapping=None;mask=np.zeros_like(actual)
   support=coords(q,m)
   for z,positive in enumerate(support):
    needed=math.ceil(len(positive)/codecs[z].k);idx=np.flatnonzero(actual[:,z].any(1))[:needed];mask[idx,z]=actual[idx,z]
   try:mapping=build(q,m,trees,mask)
   except ValueError:
    if 'refused' not in pp:raise
   if mapping is not None:
    expected_map=dict(map_sha=mapping.map_sha,positive=mapping.positive,declared_structural_zeros=256-sum(map(len,mapping.positive)),zones=mapping.zones,edges=mapping.edges,assignments=mapping.temporal.assignments,opportunities=mapping.temporal.opportunities)
    if json.loads(json.dumps(expected_map))!=pp.get('support_plan'):raise ValueError('actual current source support map mismatch')
    try:joint=prepare_joint(mapping,q,m,trees,ar)
    except ValueError:
     if 'refused' not in pp:raise
    if joint is not None:
     if json.loads(json.dumps(serial(joint)))!=pp['joint_plan']:raise ValueError('independent exact joint slot preplan mismatch')
     slots=[v for rr in joint['slots'] for v in rr if v is not None];info.update(planned_slots=len(slots),old_slots=sum(v['old_fixed_total_16ulp_all'] for v in slots),joint_slots=sum(v['meta']['status']=='exact' for v in slots),old_case=all(v['old_fixed_total_16ulp_all'] for v in slots),joint_case=joint['feasible'],shifted_slots=sum(v['meta'].get('reason')=='nearest_common_mass' for v in slots),max_coordinate_perturbation=max((max(v['meta'].get('max_coordinate_error',[0])) for v in slots),default=0),physical_positive=sum(map(len,support)),structural_zeros=256-sum(map(len,support)))
   matched_reference=None;valid=[];masses=[];states=[];matches={};poles={};features={};lex_pole=None
   for arm in pp['arms']:
    mode=arm['mode'];lg=arm['carrier'][0]
    if arm['status']!='complete':
     physical+=lg['physical_ticks'];f=lg['adjustments'][-1];z=f['column'];i=f['index'];slot=joint['slots'][z][i];ix=1 if mode=='sham' else 0;xx=unpack(f['actual_input']);d=unpack(f['planned_delta'])
     if f['clock']!=[start+lg['physical_ticks']+1]*2 or i!=lg['physical_ticks'] or digest(xx)!=f['actual_base_sha'] or f['expected_base_sha']!=slot['meta']['base_sha'][ix] or digest(d)!=slot['meta']['output_sha'][ix] or f['actual_base_sha']==f['expected_base_sha']:raise ValueError('actual changed-base refusal mismatch')
     try:verify_base(xx,d,slot['meta'],ix)
     except ValueError:pass
     else:raise ValueError('changed actual base not refused')
     for frame in lg['frames']:unpack(frame['spikes']);unpack(frame['source']);unpack(frame['mesh'])
     info['arms'].append(dict(mode=mode,status='joint_refused',reason=lg['reason'],completed=lg['physical_ticks'],column=z,slot=i,expected_base_sha=f['expected_base_sha'],actual_base_sha=f['actual_base_sha']));valid.append(False);continue
    r=audit_read(arm['read'],dpin);r.update(raw_margins(arm['read'],core,case));physical+=r['ticks'];run=lg['run'];tl=arm['transport'][0];stock=torch.from_numpy(unpack(tl['stock_pole']).copy());sp,evt=physical_window(run,start);od=context_delta(bridge,stock,ref)
    if od!=tl['original_context_delta']:raise ValueError('original stock context delta receipt mismatch')
    if mode=='extra_lexical':
     if any(np.any(unpack(v['delivered'])) or np.any(unpack(v['realized'])) for rows in run['rows'] for v in rows):raise ValueError('extra-stock lexical control carried sidecar')
     y,md=transmit(core,lex,chart,m,case['test'],stock)
     if not np.array_equal(y.numpy(),unpack(tl['actual_pole'])) or md!=tl['meta']:raise ValueError('extra-stock lexical transport mismatch')
     info['arms'].append(dict(mode=mode,status='complete',**r,original_context_delta=od,stock_pole_exact=tl['stock_pole']['sha']==pp['lexical']['transport'][0]['stock_pole']['sha'],original_mixed_exact=tl['actual_pole']['sha']==pp['lexical']['transport'][0]['mixed']['sha'],first_row_exact=arm['read']['rows'][0]['x']['sha']==lr['rows'][0]['x']['sha']));continue
    exact=True;ms=[];ix=1 if mode=='sham' else 0
    for z,rows in enumerate(run['rows']):
     for i,v in enumerate(rows):
      c=unpack(v['delivered']).reshape(-1);d=unpack(v['realized']).reshape(-1);exp=joint['outputs'][mode][z][i];exact&=bool(np.array_equal(c,d) and np.array_equal(c,exp));ms.append(str(total(d)))
      if np.any(exp):verify_base(unpack(v['raw_input']),c,joint['slots'][z][i]['meta'],ix)
    if not exact or exact!=lg['exact_realized']:raise ValueError('actual joint exact dose mismatch')
    rec=admit(mapping,q,m,trees,pin,run,max_error=1e-4);rr=asdict(rec);rr['values']=None if rec.values is None else rec.values.hex();rr=json.loads(json.dumps(rr))
    if rr!=lg['receipt']:raise ValueError('actual event field receipt mismatch')
    if mode=='carrier_lexical':matched_reference=stock.numpy().copy();lex_pole=unpack(tl['actual_pole']);y,md=transmit(core,lex,chart,m,case['test'],stock)
    elif tl['meta'] is not None:y,md=support_transmit(bridge,stock,rec,mapping,chart,lex,m,q,pin,matched_reference,control=mode)
    else:y,md=stock,None
    if not np.array_equal(y.numpy(),unpack(tl['actual_pole'])) or md!=tl['meta']:raise ValueError('actual chart cue mismatch')
    qual=bool(exact and (rec.status=='qualified_support_assisted' and tl['meta'] is not None if mode!='sham' else rec.status=='refused' and tl['meta'] is None));valid.append(qual);masses.append(ms);states.append((lg['carrier_end_sha'],lg['carrier_rng']));matches[mode]=(qual,ms,(lg['carrier_end_sha'],lg['carrier_rng']));poles[mode]=unpack(tl['actual_pole']);features[mode]=unpack(arm['read']['rows'][0]['x'])
    info['arms'].append(dict(mode=mode,status='complete',**r,receipt_status=rec.status,receipt_reason=rec.reason,physically_observed=rec.observed,declared_structural_zeros=rec.declared_zero_count,field_error=rec.max_error,transport=tl['meta'] is not None,exact=exact,stock_pole_exact=tl['stock_pole']['sha']==pp['lexical']['transport'][0]['stock_pole']['sha'],original_mixed_exact=tl['actual_pole']['sha']==pp['lexical']['transport'][0]['mixed']['sha'],first_row_exact=arm['read']['rows'][0]['x']['sha']==lr['rows'][0]['x']['sha'],context_delta=None if tl['meta'] is None else tl['meta'].get('context_delta')))
   info['physical_pair_qualified']=bool(len(valid)==5 and all(valid) and len(masses)==5 and all(v==masses[0] for v in masses) and states[0]==states[1]==states[2]==states[3]);info['measured_mask_cue_l2']=float(np.linalg.norm(poles['measured'].astype(float)-poles['mask_only'].astype(float))) if 'measured' in poles and 'mask_only' in poles else None;info['measured_mask_decoder_l2']=float(np.linalg.norm(features['measured'].astype(float)-features['mask_only'].astype(float))) if 'measured' in features and 'mask_only' in features else None;out.append(info)
  return dict(base,physical_ticks=physical,anchor_slots=anchor_slots,records=out)
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[audit(f,a.assets,a.native_dir,a.math_dir) for f in a.inputs];a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
