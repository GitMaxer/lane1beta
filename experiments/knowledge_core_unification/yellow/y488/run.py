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
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import pair as codec_pair
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,compare_strict
from dataclasses import asdict
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import read,set_projector
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core,route
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge
from experiments.knowledge_core_unification.yellow.y467.adapter import plans
from .carrier import enter,get_policy,CONTROLS,collect
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--preflight',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=a.seed
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());assert cap['arm']=='source_chart' and ev['status']=='complete'
 w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);assert chart.map_sha==cap['chart_sha']==ev['chart_sha'] and m.generation==cap['memory_generation']==ev['memory_generation']
 result=dict(seed=seed,source_chart_sha=chart.map_sha,memory_generation=m.generation,sources=sources,held=held,cases=[],scope='causal online support-only g 64 tick max, no stock lookahead, exact Y459 B/D-rest; source-positive actual branch inverse; full lexical and measured/mask/neutral/sham controls')
 def save():a.out.write_text(json.dumps(result,allow_nan=False))
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];assert data_sha256(A)==cap['A_sha'] and data_sha256(B)==cap['B_sha'] and list(loop.token_ids)==pair['token_ids']==list(range(50257)) and loop.architecture_id==pair['architecture'];assert data_sha256(loop.w_projector)==data_sha256(B)
  bpin=state_hash(core);assert bpin==cap['B_rest_sha'] and tuple(cap['B_clock'])==clocks(core) and cap['B_rng_sha']==rng_pin();result.update(B_rest_sha=bpin,B_clock=clocks(core),B_rng_sha=rng_pin())
  cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');assert cand['fit_only'] is True and cand['base_sha']==cap['A_sha'];D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert data_sha256(D)==cand['candidate_sha']==ev['seal']['direct_sha'];result['D_sha']=data_sha256(D);result['set_D']=set_projector(core,D);dpin=state_hash(core);drng=rng_pin();dclock=clocks(core);result.update(D_rest_sha=dpin,D_rng_sha=drng);del A,pair,cand;gc.collect()
  bridge=Bridge.fit(chart,lex,m);result.update(bridge_sha=bridge.sha,field_condition=bridge.condition)
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:codecs=codec_pair(trees,pos);result['codecs']=[asdict(c) for c in codecs]
  except ValueError as ex:result.update(preflight_refused=str(ex),physical_ticks=0,status='complete');save();return
  policy=get_policy(a.policy);result['policy_pin']=policy.identity
  if a.preflight:
   # Prospective availability only: source-free shadow physiology, no answer
   # prompt, no cross-arm allocation or lower threshold. A zero proposal
   # over the full horizon makes all sidecar arms zero-dose by construction.
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sources[0]['id'],'patient'));plan=make_plan(q.packet.h().reshape(2,128),codecs,packet_pin=q.packet.source_pin,policy_pin=policy.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5)
   with core.evaluation_context():pre,rec=collect(core,q,m,codecs,policy,plan,'stock_shadow')
   assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
   accepted=sum(sum(z['accepted'] for z in row['receipt']['decision']['pred']) for row in pre['records']);result['availability_preflight']=dict(source=sources[0]['id'],plan=asdict(plan),carrier=pre,accepted=accepted,actual_events=sum(sum(row['receipt']['events']) for row in pre['records']),owner_rollback_exact=True)
   if accepted==0 and pre['physical_ticks']==64 and pre['status']=='horizon_refusal':
    result['prospective_refusal']=dict(reason='zero_predicted_opportunities_full_horizon',planned_cases=len(held),planned_speech_arms=len(held)*(1+len(CONTROLS)),planned_carrier_arms=len(held)*len(CONTROLS),no_efficacy_claim=True,actual_native_speech_attempts=0,actual_physical_ticks=64)
    set_projector(core,B);assert state_hash(core)==bpin and rng_pin()==cap['B_rng_sha'] and clocks(core)==tuple(cap['B_clock']);result['B_restored_exact']=True;result['status']='complete';save();print(seed,'prospective_refusal',accepted,result['availability_preflight']['actual_events'],flush=True);return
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
   plan=make_plan(q.packet.h().reshape(2,128),codecs,packet_pin=q.packet.source_pin,policy_pin=policy.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);pp['plan']=asdict(plan)
   for mode in CONTROLS:
    cl=[];tl=[]
    with enter(core,q,m,codecs,policy,plan,bridge,chart,lex,mode,origref,cl,tl,matched_reference=matched_ref):rd=read(core,[case])
    assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
    if mode=='carrier_lexical' and len(tl)==1 and 'stock_pole' in tl[0] and cl[0]['field']['status']=='qualified_online_support':matched_ref=unpack(tl[0]['stock_pole'])
    pp['arms'].append(dict(mode=mode,status='complete',read=rd,carrier=cl,transport=tl));print(seed,case['id'],mode,cl[0]['status'],cl[0]['physical_ticks'],cl[0]['field']['status'],rd['report']['rows'][0]['observed_output'],rd['report']['rows'][0]['completed_correct'],flush=True)
   arms={a['mode']:a['carrier'][0] for a in pp['arms']};reference=arms['carrier_lexical'];rr={'rows':[x['receipt'] for x in reference['records']]};comparisons={}
   for mode in ('measured','mask_only','neutral','sham'):
    x=arms[mode];s=compare_strict(rr,{'rows':[v['receipt'] for v in x['records']]});s.update(physical_window_match=x['physical_ticks']==reference['physical_ticks'],carrier_end_match=x['carrier_end_sha']==reference['carrier_end_sha'],carrier_rng_match=x['carrier_rng']==reference['carrier_rng'])
    comparisons[mode]=s
   pp['strict']=comparisons;result['cases'].append(pp);save()
  set_projector(core,B);assert state_hash(core)==bpin and rng_pin()==cap['B_rng_sha'] and clocks(core)==tuple(cap['B_clock']);result['B_restored_exact']=True;result['status']='complete';save()
 except BaseException as ex:result.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()
