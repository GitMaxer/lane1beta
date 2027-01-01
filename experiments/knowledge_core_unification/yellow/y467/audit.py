"""Independent exact Y459 reload + lexical/seam/native physical receipt audit (no ticks)."""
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
from ..y459.capture import fixture,make_core
if __package__:
 from .bridge import Bridge
 from .adapter import plans,total
else:
 from bridge import Bridge
 from adapter import plans,total


def audit_read(r,dpin):
 if r['owner_sha']!=dpin or r['rollback_exact'] is not True:raise ValueError('native owner receipt mismatch')
 g=r['report'];row=g['rows'][0]
 if g['case_count']!=1 or g['registered_vocab_count']!=50257 or g['observed_rollout_receipts_verified'] is not True or row['native_surface_verified'] is not True or g['physical_ticks']!=row['physical_ticks'] or g['physical_ticks']<1 or row['completed_correct'] and (row['empty'] or not row['learned_eos']):raise ValueError('strict full vocabulary EOS receipt mismatch')
 return dict(ticks=g['physical_ticks'],output=row['observed_output'],correct=row['completed_correct'],eos=row['learned_eos'],empty=row['empty'],first_eventful=bool(r['rows'][0]['native_eventful']),first_x=r['rows'][0]['x']['sha'],first_scores=r['rows'][0]['scores_sha'])

def audit(file,assets,native_dir,math_dir):
 raw=file.read_bytes();x=json.loads(raw);seed=x['seed'];base=dict(seed=seed,raw_sha=sha256(raw).hexdigest())
 if x.get('status')!='complete':raise ValueError('incomplete owner archive')
 capfile=native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((native_dir/f'eval_{seed}_chart.json').read_text());w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,assets,w,m)
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns']
  if state_hash(core)!=cap['B_rest_sha'] or data_sha256(D)!=ev['seal']['direct_sha'] or x['D_sha']!=data_sha256(D) or chart.map_sha!=x['source_chart_sha']:raise ValueError('exact B/D/chart reload mismatch')
  set_projector(core,D);dpin=state_hash(core)
  if dpin!=x['D_rest_sha'] or rng_pin()!=x['D_rng_sha']:raise ValueError('sealed D complement mismatch')
  del D,A,pair,cand;gc.collect()
  bridge=Bridge.fit(chart,lex,m)
  if bridge.sha!=x['bridge_sha']:raise ValueError('bridge hash mismatch')
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos))
  except ValueError:codecs=None
  if codecs is not None and not all(c.map_sha==d['map_sha'] for c,d in zip(codecs,x['codecs'])):raise ValueError('native branch map mismatch')
  physical=0;out=[]
  if len(x['cases'])!=4:raise ValueError('all original held wordings required')
  for pp in x['cases']:
   case=pp['case'];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',case['source'],'patient'));packet=q.validate(m);pin=PacketPin.capture(q,m)
   if (packet.source_pin,packet.h_sha)!=(pp['source_pin'],pp['field_sha']):raise ValueError('actual held source proof mismatch')
   lr=pp['lexical']['read'];l=audit_read(lr,dpin);physical+=l['ticks'];expected=[r for r in ev['arms']['direct_margin']['rows'] if r['id']==case['id']];same=[r['scores_sha'] for r in lr['rows']]==[r['scores_sha'] for r in expected]
   if same!=pp['lexical']['same_scores'] or not same or not l['correct']:raise ValueError('exact previously admitted baseline not reproduced')
   ref=unpack(pp['lexical']['transport'][0]['stock_pole']);info=dict(case_id=case['id'],source=case['source'],phase=case['phase'],lexical=l,lexical_scores_exact=same,arms=[])
   pr=pp['postlex'];pinfo=audit_read(pr['read'],dpin);physical+=pinfo['ticks'];pl=pr['prep'][0];pstock=torch.from_numpy(unpack(pl['stock_q']).copy());expected_p,meta=transmit(core,lex,chart,m,case['test'],pstock);_,cn,cd=bridge.context(pstock,ref)
   if not np.array_equal(expected_p.numpy(),unpack(pl['actual_q'])) or cd!=pl['transport']['context_delta']:raise ValueError('slow postlex same-context receipt mismatch')
   info.update(postlex=pinfo,postlex_context_delta=cd,postlex_query_exact_vs_baseline=pl['actual_q']['sha']==pp['lexical']['transport'][0]['mixed']['sha'])
   if codecs is None:
    if pp.get('refused')!='branch_preflight':raise ValueError('silent missing physical map')
    info['refused']=pp['refused'];out.append(info);continue
   anchor=pp['anchor'];physical+=anchor['physical_ticks']
   for z,rows in enumerate(anchor['rows']):
    if len(rows)!=8 or any(np.any(unpack(v['delivered'])) or np.any(unpack(v['realized'])) for v in rows):raise ValueError('stock anchor carried drive')
   op=opportunities(anchor['frames']);info['anchor_slots']=[list(map(int,np.flatnonzero(op[:,z].any(1)))) for z in range(2)]
   if op.tolist()!=pp['anchor_event_mask'] or anchor['source']!=packet.source_pin or anchor['field_sha']!=packet.h_sha:raise ValueError('actual anchor source/slot proof mismatch')
   try:mapping=plan(codecs,op,support_version='Y467-trained-chart-event-full8',method='facet',min_active_facets=4)
   except ValueError:
    if not pp.get('refused','').startswith('prospective_event_map_or_dose:') or pp['arms']:raise
    info['refused']=pp['refused'];out.append(info);continue
   if mapping.map_sha!=pp['map']['map_sha']:raise ValueError('event map receipt mismatch')
   ds=plans(mapping,q,m);masses=[];valid=[]
   for arm in pp['arms']:
    mode=arm['mode'];log=arm['prep'][0]
    if arm['status']!='complete':
     physical+=log['physical_ticks'];f=log['adjustments'][-1];_,check=allocate(unpack(f['actual_input']),unpack(f['requested_delta']))
     if check['status']!=f['status'] or check['status']=='exact':raise ValueError('actual strict dose failure mismatch')
     info['arms'].append(dict(mode=mode,status='dose_refused',completed=log['physical_ticks']));valid.append(False);continue
    v=audit_read(arm['read'],dpin);physical+=v['ticks'];run=log['run'];rec=admit(mapping,trees,q,m,pin,run);rd=asdict(rec);rd['values']=None if rec.values is None else rec.values.hex()
    if rd!=log['receipt']:raise ValueError('actual event-derived field receipt mismatch')
    exact=True;mass=[]
    for z,rows in enumerate(run['rows']):
     for i,r in enumerate(rows):
      c=unpack(r['delivered']).reshape(-1);d=unpack(r['realized']).reshape(-1);exp=ds[mode][0][z][i];exact&=bool(np.array_equal(c,d) and np.array_equal(c>0,exp>0) and total(c)==ds[mode][2][z][i]);mass.append(str(total(d)))
    if exact!=log['exact_realized']:raise ValueError('actual exact slot dose mismatch')
    stock=torch.from_numpy(unpack(log['stock_q']).copy());meta=log['transport']
    if meta is not None:
     y,md=bridge.transmit(stock,rec,chart,lex,m,q,pin,ref,neutral=mode=='neutral')
     if not np.array_equal(y.numpy(),unpack(log['actual_q'])) or md!=meta:raise ValueError('continuous actual field chart receipt mismatch')
    elif not np.array_equal(stock.numpy(),unpack(log['actual_q'])):raise ValueError('unqualified chart delivery')
    valid.append(bool(exact and (rec.status=='qualified_observation' and meta is not None if mode!='sham' else rec.status=='refused' and meta is None)));masses.append(mass)
    info['arms'].append(dict(mode=mode,status='complete',**v,receipt_status=rec.status,receipt_reason=rec.reason,field_error=rec.max_error,transport=meta is not None,exact=exact,context_delta=None if meta is None else meta['context_delta']))
   info['physical_pair_qualified']=bool(len(valid)==3 and all(valid) and len(masses)==3 and masses[0]==masses[1]==masses[2]);out.append(info)
  return dict(base,physical_ticks=physical,bridge_sha=bridge.sha,field_condition=bridge.condition,D_rest_sha=dpin,records=out)
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[audit(f,a.assets,a.native_dir,a.math_dir) for f in a.inputs];a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
