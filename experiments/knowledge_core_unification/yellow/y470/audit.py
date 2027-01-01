"""Independent exact trained checkpoint and fixed24 physical-carrier pre-prep audit."""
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
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan,PacketPin
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y456.lane import admit
from experiments.knowledge_core_unification.yellow.y458.chart import transmit
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge
from experiments.knowledge_core_unification.yellow.y467.adapter import plans,total
from experiments.knowledge_core_unification.yellow.y467.audit import audit_read
if __package__:
 from .carrier import first_three,context_delta,TICKS
else:
 from carrier import first_three,context_delta,TICKS


def physical_window(run,start):
 if run['physical_ticks']!=TICKS or len(run['frames'])!=TICKS or [f['tick'] for f in run['frames']]!=list(range(start+1,start+TICKS+1)) or len(run['rows'])!=2 or any(len(z)!=TICKS for z in run['rows']):raise ValueError('fixed24 actual carrier clock/row mismatch')
 sp=ev=0
 for f in run['frames']:
  s=unpack(f['spikes']);src=unpack(f['source']);unpack(f['mesh']);z=unpack(f['zone_state'])
  if s.shape!=(2,1,128) or not np.isin(s,[0,1]).all() or src.dtype.kind not in 'iu' or z.shape!=(2,3):raise ValueError('actual native frame shape')
  sp+=int(s.sum());ev+=int((src>=0).sum())
 for z in run['rows']:
  for i,r in enumerate(z):
   if r['index']!=i or r['tick']!=[start+i+1]*2:raise ValueError('actual carrier branch clock mismatch')
 return sp,ev


def raw_margins(readout,core,case):
    W=core.spiking_language_loop.w_projector;target=core.encode_text(case['answer'])
    if len(target)!=1:raise ValueError('single expected lexical token required')
    margins={};first_correct=False
    for row in readout['rows']:
        x=torch.from_numpy(unpack(row['x']).copy()).to(W);score=x@W
        if data_sha256(score)!=row['scores_sha'] or int(score.argmax())!=row['winner']:raise ValueError('independent exact native score SHA mismatch')
        if row['position']==0:
            first_correct=bool(row['native_eventful'] and row['selected']==target[0]);i=target[0]
            other=score.clone();other[i]=-torch.inf;margins['first_target_margin']=float(score[i]-other.max())
        elif row['position']==1 and first_correct:
            i=core.eos_token_id;other=score.clone();other[i]=-torch.inf;margins['earned_eos_margin']=float(score[i]-other.max())
    return margins

def audit(file,assets,native_dir,math_dir):
 raw=file.read_bytes();x=json.loads(raw);seed=x['seed'];base=dict(seed=seed,raw_sha=sha256(raw).hexdigest())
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
  try:op=first_three(ar['frames']);mapping=plan(codecs,op,support_version='Y470-first3-own-zone-fixed24',method='facet',min_active_facets=4)
  except ValueError:
   if not x.get('capacity_refused'):raise
   mapping=None
  if mapping is not None and (x['map']['map_sha']!=mapping.map_sha or x['map']['assignments']!=[[list(v) for v in rr] for rr in mapping.assignments]):raise ValueError('fixed first-three map mismatch')
  out=[]
  if len(x['cases'])!=4:raise ValueError('all original held wordings required')
  for pp in x['cases']:
   case=pp['case'];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',case['source'],'patient'));packet=q.validate(m);pin=PacketPin.capture(q,m)
   if (packet.source_pin,packet.h_sha)!=(pp['source_pin'],pp['field_sha']):raise ValueError('actual held source proof mismatch')
   lr=pp['lexical']['read'];l=audit_read(lr,dpin);physical+=l['ticks'];expected=[r for r in ev['arms']['direct_margin']['rows'] if r['id']==case['id']];same=[r['scores_sha'] for r in lr['rows']]==[r['scores_sha'] for r in expected]
   if same!=pp['lexical']['same_scores'] or not same or not l['correct']:raise ValueError('exact original lexical baseline not reproduced')
   ref=unpack(pp['lexical']['transport'][0]['stock_pole']);l.update(raw_margins(lr,core,case));info=dict(case_id=case['id'],source=case['source'],phase=case['phase'],lexical=l,arms=[])
   if mapping is not None:prepared=plans(mapping,q,m)
   matched_reference=None;valid=[];masses=[];states=[];carrier_states=[];matches={};lex_pole=None;lex_x=None
   for arm in pp['arms']:
    mode=arm['mode'];lg=arm['carrier'][0]
    if arm['status']!='complete':
     physical+=lg['physical_ticks'];f=lg['adjustments'][-1];_,check=allocate(unpack(f['actual_input']),unpack(f['requested_delta']))
     if check['status']!=f['status'] or check['status']=='exact' or [v['tick'] for v in lg['frames']]!=list(range(start+1,start+1+lg['physical_ticks'])) or f['clock']!=[start+lg['physical_ticks']+1]*2:raise ValueError('actual strict dose failure mismatch')
     info['arms'].append(dict(mode=mode,status='dose_refused',completed=lg['physical_ticks']));valid.append(False);continue
    r=audit_read(arm['read'],dpin);r.update(raw_margins(arm['read'],core,case));physical+=r['ticks'];run=lg['run'];tl=arm['transport'][0];stock=torch.from_numpy(unpack(tl['stock_pole']).copy())
    if lg['physical_ticks']!=TICKS or [f['tick'] for f in run['frames']]!=list(range(start+1,start+TICKS+1)) or run['source']!=packet.source_pin or run['field_sha']!=packet.h_sha:raise ValueError('fixed24 actual carrier source/clock mismatch')
    sp,evt=physical_window(run,start);od=context_delta(bridge,stock,ref)
    if od!=tl['original_context_delta']:raise ValueError('original stock context delta receipt mismatch')
    if mode=='extra_lexical':
     if any(np.any(unpack(v['delivered'])) or np.any(unpack(v['realized'])) for rows in run['rows'] for v in rows):raise ValueError('extra-stock lexical control carried sidecar')
     y,md=transmit(core,lex,chart,m,case['test'],stock)
     if not np.array_equal(y.numpy(),unpack(tl['actual_pole'])) or md!=tl['meta']:raise ValueError('extra-stock lexical transport mismatch')
     info['arms'].append(dict(mode=mode,status='complete',**r,original_context_delta=od,carrier_spikes=sp,carrier_mesh_events=evt));continue
    ds,scale,mass=prepared['event' if mode=='carrier_lexical' else mode];exact=True;ms=[]
    for z,rows in enumerate(run['rows']):
     for i,v in enumerate(rows):
      c=unpack(v['delivered']).reshape(-1);d=unpack(v['realized']).reshape(-1);exp=ds[z][i];exact&=bool(np.array_equal(c,d) and np.array_equal(c>0,exp>0) and total(c)==mass[z][i]);ms.append(str(total(d)))
      if np.any(exp):exact&=bool(np.abs(c.view(np.uint32).astype(np.int64)-exp.view(np.uint32).astype(np.int64)).max()<=16)
    if exact!=lg['exact_realized']:raise ValueError('actual exact slot dose mismatch')
    rec=admit(mapping,trees,q,m,pin,run);rr=asdict(rec);rr['values']=None if rec.values is None else rec.values.hex();rr=json.loads(json.dumps(rr))
    if rr!=lg['receipt']:raise ValueError('actual current event field receipt mismatch')
    if mode=='carrier_lexical':
     matched_reference=stock.numpy().copy();lex_pole=unpack(tl['actual_pole']);lex_x=unpack(arm['read']['rows'][0]['x']);y,md=transmit(core,lex,chart,m,case['test'],stock)
     if not np.array_equal(y.numpy(),unpack(tl['actual_pole'])) or md!=tl['meta']:raise ValueError('carrier lexical wrong cue')
    elif tl['meta'] is not None:
     y,md=bridge.transmit(stock,rec,chart,lex,m,q,pin,matched_reference,neutral=mode=='neutral')
     if not np.array_equal(y.numpy(),unpack(tl['actual_pole'])) or md!=tl['meta']:raise ValueError('actual measured pre-prep cue mismatch')
    elif not np.array_equal(stock.numpy(),unpack(tl['actual_pole'])):raise ValueError('unqualified chart cue')
    qual=bool(exact and (rec.status=='qualified_observation' and tl['meta'] is not None if mode!='sham' else rec.status=='refused' and tl['meta'] is None));valid.append(qual);masses.append(ms);states.append((lg['carrier_end_sha'],lg['carrier_rng']));carrier_states.append(mode);matches[mode]=(qual,ms,(lg['carrier_end_sha'],lg['carrier_rng']))
    if lex_pole is not None:r['pole_delta_vs_carrier_lexical']=float(np.linalg.norm(unpack(tl['actual_pole']).astype(float)-lex_pole))
    if lex_x is not None:r['first_x_delta_vs_carrier_lexical']=float(np.linalg.norm(unpack(arm['read']['rows'][0]['x']).astype(float)-lex_x))
    info['arms'].append(dict(mode=mode,status='complete',**r,original_context_delta=od,receipt_status=rec.status,receipt_reason=rec.reason,field_error=rec.max_error,transport=tl['meta'] is not None,exact=exact,context_delta=None if tl['meta'] is None else tl['meta'].get('context_delta'),carrier_spikes=sp,carrier_mesh_events=evt))
   info['event_neutral_matched']=bool(all(k in matches for k in ('event','neutral')) and all(matches[k][0] for k in ('event','neutral')) and matches['event'][1:]==matches['neutral'][1:]);info['carrier_lexical_event_neutral_matched']=bool(info['event_neutral_matched'] and 'carrier_lexical' in matches and matches['carrier_lexical'][0] and matches['carrier_lexical'][1:]==matches['event'][1:]);
   info['physical_pair_qualified']=bool(len(valid)==4 and all(valid) and len(masses)==4 and all(v==masses[0] for v in masses) and states[0]==states[1]==states[2]);out.append(info)
  return dict(base,physical_ticks=physical,anchor_slots=anchor_slots,planned_slots=None if mapping is None else [list(map(int,np.flatnonzero(op[:,z].any(1)))) for z in range(2)],capacity_refused=x.get('capacity_refused'),records=out)
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[audit(f,a.assets,a.native_dir,a.math_dir) for f in a.inputs];a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
