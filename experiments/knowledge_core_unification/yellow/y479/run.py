"""Train-state fixed neutral carrier windows → actual field chart before fast prep.
Exact Y459 D/B-rest, no held tuning, no native learning.
"""
import argparse,json,gc
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y478.support_lane import build,coords
import math
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import read,set_projector
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core,route
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge
from experiments.knowledge_core_unification.yellow.y467.adapter import plans
if __package__:
 from .carrier import collect,enter,TICKS,JointRefusal,ORDERS
 from .joint import prepare_joint,serial
else:
 from carrier import collect,enter,TICKS,JointRefusal,ORDERS
 from joint import prepare_joint,serial
MODES=('extra_lexical','carrier_lexical','measured','mask_only','neutral','sham')

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=a.seed
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());assert cap['arm']=='source_chart' and ev['status']=='complete'
 w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);assert chart.map_sha==cap['chart_sha']==ev['chart_sha'] and m.generation==cap['memory_generation']==ev['memory_generation']
 result=dict(seed=seed,source_chart_sha=chart.map_sha,memory_generation=m.generation,sources=sources,held=held,cases=[],neutral_order=ORDERS[0],scope='joint preplanned exact per-slot mass from stock raw x; fixed one neutral eight-tick support-assisted carrier windows before original native preparation, exact Y459 D/B-rest; lexical/neutral/sham controls, no new learning')
 def save():a.out.write_text(json.dumps(result,allow_nan=False))
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];assert data_sha256(A)==cap['A_sha'] and data_sha256(B)==cap['B_sha'] and list(loop.token_ids)==pair['token_ids']==list(range(50257)) and loop.architecture_id==pair['architecture'];assert data_sha256(loop.w_projector)==data_sha256(B)
  bpin=state_hash(core);assert bpin==cap['B_rest_sha'] and tuple(cap['B_clock'])==clocks(core) and cap['B_rng_sha']==rng_pin();result.update(B_rest_sha=bpin,B_clock=clocks(core),B_rng_sha=rng_pin())
  cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');assert cand['fit_only'] is True and cand['base_sha']==cap['A_sha'];D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert data_sha256(D)==cand['candidate_sha']==ev['seal']['direct_sha'];result['D_sha']=data_sha256(D);result['set_D']=set_projector(core,D);dpin=state_hash(core);drng=rng_pin();dclock=clocks(core);result.update(D_rest_sha=dpin,D_rng_sha=drng);del A,pair,cand;gc.collect()
  bridge=Bridge.fit(chart,lex,m);result.update(bridge_sha=bridge.sha,field_condition=bridge.condition)
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos));result['codecs']=[c.__dict__ for c in codecs]
  except ValueError as ex:result.update(preflight_refused=str(ex),physical_ticks=0,status='complete');save();return
  # One source-free anchor per actual trained owner, independent of all held
  # prompt/answer outcomes; q0 is only a current integrity pin, zero sidecar.
  q0=QualifiedPacket.issue(m,(*HOME,'sense','agent',held[0]['source'],'patient'));alog=[]
  with core.evaluation_context():collect(core,q0,m,codecs,alog,order=ORDERS[0])
  assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
  anchor=alog[0];result['anchor']=anchor
  op=opportunities(anchor['run']['frames']);result['anchor_opportunities']=op.tolist()
  result['status']='running';save();old=ev['arms']['direct_margin']
  for case in held:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',case['source'],'patient'));pp=dict(case=case,source_pin=q.packet.source_pin,field_sha=q.packet.h_sha,arms=[])
   lexlog=[]
   with route(core,lex,chart,m,'source_chart',lexlog):lr=read(core,[case])
   assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
   target=next(z for z in old['report']['rows'] if z['case_id']==case['id']);exp_rows=[z for z in old['rows'] if z['id']==case['id']];same=[z['scores_sha'] for z in lr['rows']]==[z['scores_sha'] for z in exp_rows]
   pp['lexical']=dict(read=lr,transport=lexlog,original_output=target['observed_output'],same_scores=same,baseline_reproduced=bool(lr['report']['rows'][0]['completed_correct'] and target['completed_correct'] and same))
   if len(lexlog)!=1 or lexlog[0].get('status')!='source_chart':pp['refused']='original_lexical_context_unavailable';result['cases'].append(pp);save();continue
   origref=unpack(lexlog[0]['stock_pole']);matched_ref=None
   modes=MODES;mapping=None;joint=None
   try:
    support=coords(q,m);mask=np.zeros_like(op)
    for z,positive in enumerate(support):
     needed=math.ceil(len(positive)/codecs[z].k);idx=np.flatnonzero(op[:,z].any(1))[:needed];mask[idx,z]=op[idx,z]
    mapping=build(q,m,trees,mask);pp['support_plan']=dict(map_sha=mapping.map_sha,positive=mapping.positive,declared_structural_zeros=256-sum(map(len,mapping.positive)),zones=mapping.zones,edges=mapping.edges,assignments=mapping.temporal.assignments,opportunities=mapping.temporal.opportunities)
    joint=prepare_joint(mapping,q,m,trees,anchor['run']);pp['joint_plan']=serial(joint)
    if not joint['feasible']:pp['refused']='joint_preflight_unavailable';modes=('extra_lexical',)
   except ValueError as ex:pp['refused']='support_or_configured_joint_slot:'+str(ex);modes=('extra_lexical',)
   for mode in modes:
    cl=[];tl=[];rd=None
    prepared=None if mode=='extra_lexical' else joint
    try:
     with enter(core,q,m,codecs if mapping is None or mode=='extra_lexical' else mapping.temporal.codecs,mapping,bridge,chart,lex,mode,origref,cl,tl,order=ORDERS[0],prepared=prepared,matched_reference=matched_ref):rd=read(core,[case])
    except BaseException as ex:
     if not cl or cl[-1].get('status')!='joint_refused_before_slot_delivery':raise
     assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
     pp['arms'].append(dict(mode=mode,status='joint_refused',reason=type(ex).__name__+': '+str(ex),carrier=cl,transport=tl));continue
    assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
    if mode=='carrier_lexical' and len(tl)==1 and 'stock_pole' in tl[0] and cl[0]['exact_realized']:matched_ref=unpack(tl[0]['stock_pole'])
    pp['arms'].append(dict(mode=mode,status='complete',read=rd,carrier=cl,transport=tl));print(seed,case['id'],mode,rd['report']['rows'][0]['observed_output'],rd['report']['rows'][0]['completed_correct'],flush=True)
   result['cases'].append(pp);save()
  set_projector(core,B);assert state_hash(core)==bpin and rng_pin()==cap['B_rng_sha'] and clocks(core)==tuple(cap['B_clock']);result['B_restored_exact']=True;result['status']='complete';save()
 except BaseException as ex:result.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()
