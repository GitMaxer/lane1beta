"""Independent exact native full/support-assisted field and frozen robust score audit."""
import argparse,json,gc,math
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import numpy as np,torch
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan,PacketPin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y456.lane import admit as admit24
from experiments.knowledge_core_unification.yellow.y458.chart import transmit
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge
from experiments.knowledge_core_unification.yellow.y467.audit import audit_read
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins,physical_window as physical24
from experiments.knowledge_core_unification.yellow.y470.carrier import context_delta
from experiments.knowledge_core_unification.yellow.y475.joint_dose import verify_base,digest,mass,rational
from experiments.knowledge_core_unification.yellow.y476.carrier import first_three
from experiments.knowledge_core_unification.yellow.y476.joint import prepare_joint as plan24,serial
from experiments.knowledge_core_unification.yellow.y478.support_lane import build,coords,admit as admit8,transmit as transmit8
from experiments.knowledge_core_unification.yellow.y479.joint import prepare_joint as plan8
from experiments.knowledge_core_unification.yellow.y479.audit import physical_window as physical8
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core
from experiments.knowledge_core_unification.yellow.y515.carrier24 import mask_transmit
from experiments.knowledge_core_unification.yellow.y515.run import MODES

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--robust',type=Path,required=True);p.add_argument('--robust-raw',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.input.read_bytes();x=json.loads(raw);seed=27561
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());rr=json.loads(a.robust_raw.read_text());w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);assert x['status']=='complete' and x['held']==held and x['robust_seal']==rr['seal'];out=dict(raw_sha=sha256(raw).hexdigest(),seed=seed,physical_ticks=0,score_rows=0,anchors={},records=[])
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha'];rc=torch.load(a.robust,weights_only=False,map_location='cpu');assert rc['D_sha']==data_sha256(D)==x['D_sha'] and rc['seal']==rr['seal'];C=D.clone();C[:,rc['columns']]=rc['candidate_columns'];assert data_sha256(C)==rr['seal']['candidate_sha']==x['C_sha'];set_projector(core,C);cpin=state_hash(core);assert x['C_rest_sha']==cpin and x['C_rng_sha']==rng_pin() and x['B_clock']==list(clocks(core));del A,D,C,pair,cand,rc;gc.collect()
  bridge=Bridge.fit(chart,lex,m);assert bridge.sha==x['bridge_sha'];trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos));assert all(c.map_sha==z['map_sha'] for c,z in zip(codecs,x['codecs']));start=x['B_clock'][0]
  anchors={}
  for n,phys in ((8,physical8),(24,physical24)):
   lg=x['anchors'][str(n)];ar=lg['run'];phys(ar,start);assert lg['physical_ticks']==n and all(not np.any(unpack(v['delivered'])) and not np.any(unpack(v['realized'])) for rows in ar['rows'] for v in rows);anchors[n]=ar;out['physical_ticks']+=n;op=opportunities(ar['frames']);out['anchors'][str(n)]=[list(map(int,np.flatnonzero(op[:,z].any(1)))) for z in range(2)]
  try:mp24=plan(codecs,first_three(anchors[24]['frames']),support_version='Y470-first3-own-zone-fixed24',method='facet',min_active_facets=4);mp24.verify_trees(trees);assert x['map24']['map_sha']==mp24.map_sha
  except ValueError:
   assert x.get('capacity24_refused');mp24=None
  def audit_score(v,c):
   z=audit_read(v,cpin);z.update(raw_margins(v,core,c));out['physical_ticks']+=z['ticks'];out['score_rows']+=len(v['rows']);return z
  for pp,c in zip(x['cases'],held,strict=True):
   assert pp['case']==c;q=QualifiedPacket.issue(m,(*HOME,'sense','agent',c['source'],'patient'));p=q.validate(m);pin=PacketPin.capture(q,m);assert (p.source_pin,p.h_sha)==(pp['source_pin'],pp['field_sha']);lr=pp['lexical']['read'];l=audit_score(lr,c);ref=unpack(pp['lexical']['transport'][0]['stock_pole']);info=dict(id=c['id'],phase=c['phase'],lexical=l,panels={});expected=next(v for v in rr['held']['robust']['rows'] if v['case']['id']==c['id'] and v['duration']==0);assert [v['scores_sha'] for v in lr['rows']]==[v['scores_sha'] for v in expected['read']['rows']] and pp['lexical']['exact_Y504']
   for n in (8,24):
    panel=pp['panels'][str(n)];z=dict(duration=n,arms=[],physical_pair_qualified=False);mp=None;joint=None
    try:
     if n==24:
      if mp24 is None:raise ValueError('capacity')
      mp=mp24;joint=plan24(mp,q,m,anchors[n]);assert x['map24']['map_sha']==mp.map_sha
     else:
      op=opportunities(anchors[8]['frames']);mask=np.zeros_like(op);support=coords(q,m)
      for j,positive in enumerate(support):
       needed=math.ceil(len(positive)/BranchCodec.fit(trees[j],positive).k);ix=np.flatnonzero(op[:,j].any(1))[:needed];mask[ix,j]=op[ix,j]
      mp=build(q,m,trees,mask);assert mp.map_sha==panel['support_plan']['map_sha'];joint=plan8(mp,q,m,trees,anchors[n])
     assert json.loads(json.dumps(serial(joint)))==panel['joint_plan'];slots=[v for rows in joint['slots'] for v in rows if v is not None];z.update(slots=len(slots),shifted=sum(v['meta']['reason']=='nearest_common_mass' for v in slots),all_joint=joint['feasible'])
    except ValueError:assert 'refused' in panel
    if joint is None or not joint['feasible']:assert len(panel['arms'])==1
    else:assert [v['mode'] for v in panel['arms']]==list(MODES)
    valid=[];masses=[];states=[];matched=None;poles={};features={}
    for arm in panel['arms']:
     mode=arm['mode'];lg=arm['carrier'][0]
     if arm['status']!='complete':
      out['physical_ticks']+=lg['physical_ticks'];f=lg['adjustments'][-1];j=f['column'];i=f['index'];slot=joint['slots'][j][i];ix=1 if mode=='sham' else 0;xx=unpack(f['actual_input']);d=unpack(f['planned_delta']);assert f['clock']==[start+lg['physical_ticks']+1]*2 and digest(xx)==f['actual_base_sha'] and f['expected_base_sha']==slot['meta']['base_sha'][ix] and digest(d)==slot['meta']['output_sha'][ix];
      try:verify_base(xx,d,slot['meta'],ix)
      except ValueError:pass
      else:raise ValueError('bad refusal')
      valid.append(False);z['arms'].append(dict(mode=mode,status='joint_refused',reason=lg['reason'],completed=lg['physical_ticks']));continue
     r=audit_score(arm['read'],c);run=lg['run'];tl=arm['transport'][0];stock=torch.from_numpy(unpack(tl['stock_pole']).copy());(physical8 if n==8 else physical24)(run,start);assert tl['original_context_delta']==context_delta(bridge,stock,ref)
     if mode=='extra_lexical':
      assert all(not np.any(unpack(v['delivered'])) and not np.any(unpack(v['realized'])) for rows in run['rows'] for v in rows);y,md=transmit(core,lex,chart,m,c['test'],stock);expected=next(v for v in rr['held']['robust']['rows'] if v['case']['id']==c['id'] and v['duration']==n);assert [v['scores_sha'] for v in arm['read']['rows']]==[v['scores_sha'] for v in expected['read']['rows']] and arm['exact_Y504'];assert np.array_equal(y.numpy(),unpack(tl['actual_pole'])) and md==tl['meta'];z['arms'].append(dict(mode=mode,status='complete',**r,exact_Y504=True));continue
     internal='event' if n==24 and mode in ('measured','mask_only') else mode;ix=1 if mode=='sham' else 0;ms=[]
     for j,rows in enumerate(run['rows']):
      for i,v in enumerate(rows):
       d=unpack(v['delivered']).reshape(-1);real=unpack(v['realized']).reshape(-1);exp=joint['outputs'][internal][j][i];assert np.array_equal(d,real) and np.array_equal(d,exp);ms.append(rational(mass(d)))
       if np.any(exp):verify_base(unpack(v['raw_input']),d,joint['slots'][j][i]['meta'],ix)
     assert lg['exact_realized'];rec=admit8(mp,q,m,trees,pin,run,max_error=1e-4) if n==8 else admit24(mp,trees,q,m,pin,run,max_error=1e-4);rd=asdict(rec);rd['values']=None if rec.values is None else rec.values.hex();assert json.loads(json.dumps(rd))==lg['receipt'];
     if mode=='carrier_lexical':matched=stock.numpy().copy();y,md=transmit(core,lex,chart,m,c['test'],stock)
     elif tl['meta'] is None:y,md=stock,None
     elif n==8:y,md=transmit8(bridge,stock,rec,mp,chart,lex,m,q,pin,matched,control=mode)
     elif mode=='mask_only':y,md=mask_transmit(bridge,stock,rec,chart,lex,m,q,pin,matched)
     else:y,md=bridge.transmit(stock,rec,chart,lex,m,q,pin,matched,neutral=mode=='neutral')
     assert np.array_equal(y.numpy(),unpack(tl['actual_pole'])) and md==tl['meta'];qual=bool(rec.status==('qualified_support_assisted' if n==8 else 'qualified_observation') and tl['meta'] is not None) if mode!='sham' else rec.status=='refused' and tl['meta'] is None;valid.append(qual);masses.append(ms);states.append((lg['carrier_end_sha'],lg['carrier_rng']));poles[mode]=unpack(tl['actual_pole']);features[mode]=unpack(arm['read']['rows'][0]['x']);z['arms'].append(dict(mode=mode,status='complete',**r,receipt_status=rec.status,receipt_reason=rec.reason,field_error=rec.max_error,observed=rec.observed if n==8 else rec.observed_slots,positive=rec.observed if n==8 else rec.observed_positive,declared_structural_zeros=rec.declared_zero_count if n==8 else 0,transport=tl['meta'] is not None))
    z['physical_pair_qualified']=bool(len(valid)==5 and all(valid) and len(masses)==5 and all(v==masses[0] for v in masses) and states[0]==states[1]==states[2]==states[3]);z['measured_mask_cue_l2']=float(np.linalg.norm(poles['measured'].astype(float)-poles['mask_only'].astype(float))) if 'measured' in poles and 'mask_only' in poles else None;z['measured_mask_decoder_l2']=float(np.linalg.norm(features['measured'].astype(float)-features['mask_only'].astype(float))) if 'measured' in features and 'mask_only' in features else None;info['panels'][str(n)]=z
   out['records'].append(info)
  a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
