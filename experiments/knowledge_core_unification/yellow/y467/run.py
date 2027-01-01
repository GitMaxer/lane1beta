"""Reload exact Y459 trained B-rest and sealed D; physically measured field into existing Q.
Actual native raw full-vocab and EOS, no projector fit or answer lookup.
"""
import argparse,json,gc
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y433.run import run as anchor_run
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import read,set_projector
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from ziwago.organism.trainer_handoff import data_sha256
from ..y459.capture import fixture,make_core,route
if __package__:
 from .bridge import Bridge
 from .adapter import enter,plans,DoseRefusal
else:
 from bridge import Bridge
 from adapter import enter,plans,DoseRefusal


def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=a.seed
 capfile=a.native_dir/f'capture_{seed}_chart.json';evfile=a.native_dir/f'eval_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads(evfile.read_text());assert cap['arm']=='source_chart' and ev['arm']=='source_chart' and ev['status']=='complete'
 w,m,sources,fits,held=fixture(seed);assert {v['id'] for v in sources}=={v['id'] for v in cap['sources']};core,lex,chart=make_core(seed,a.assets,w,m);assert chart.map_sha==cap['chart_sha']==ev['chart_sha'] and m.generation==cap['memory_generation']==ev['memory_generation']
 result=dict(seed=seed,source_chart_sha=chart.map_sha,memory_generation=m.generation,sources=sources,held=held,capture_sha=data_sha256(cap),original_eval_sha=data_sha256(ev),cases=[],scope='same admitted Y459 D/B-rest; lexical baseline, stock slow postlex seam, actual event field→fixed lexical Q, neutral, sham; no learned projector change')
 def save():a.out.write_text(json.dumps(result,allow_nan=False))
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];assert data_sha256(A)==cap['A_sha'] and data_sha256(B)==cap['B_sha'] and list(loop.token_ids)==pair['token_ids']==list(range(50257)) and loop.architecture_id==pair['architecture'];assert data_sha256(loop.w_projector)==data_sha256(B)
  bpin=state_hash(core);assert bpin==cap['B_rest_sha'] and tuple(cap['B_clock'])==clocks(core) and cap['B_rng_sha']==rng_pin();result['B_rest_sha']=bpin;result['B_clock']=clocks(core);result['B_rng_sha']=rng_pin()
  cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');assert cand['fit_only'] is True and cand['base_sha']==cap['A_sha'];D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert data_sha256(D)==cand['candidate_sha']==ev['seal']['direct_sha'];result['D_sha']=data_sha256(D);result['set_D']=set_projector(core,D);dpin=state_hash(core);drng=rng_pin();dclock=clocks(core);result['D_rest_sha']=dpin;result['D_rng_sha']=drng
  del A,pair,cand;gc.collect()
  try:bridge=Bridge.fit(chart,lex,m);result['bridge_sha']=bridge.sha;result['field_condition']=bridge.condition
  except ValueError as ex:bridge=None;result['bridge_refused']=str(ex)
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos));result['codecs']=[c.__dict__ for c in codecs]
  except ValueError as ex:codecs=None;result['branch_preflight_refused']=str(ex)
  old=ev['arms']['direct_margin'];result['status']='running';save()
  for case in held:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',case['source'],'patient'));pp=dict(case=case,source_pin=q.packet.source_pin,field_sha=q.packet.h_sha,arms=[])
   lexlog=[]
   with route(core,lex,chart,m,'source_chart',lexlog):lr=read(core,[case])
   assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
   target=next(z for z in old['report']['rows'] if z['case_id']==case['id']);exp_rows=[z for z in old['rows'] if z['id']==case['id']];same_scores=[z['scores_sha'] for z in lr['rows']]==[z['scores_sha'] for z in exp_rows]
   pp['lexical']=dict(read=lr,transport=lexlog,original_output=target['observed_output'],same_scores=same_scores,baseline_reproduced=bool(lr['report']['rows'][0]['completed_correct'] and target['completed_correct'] and same_scores))
   if len(lexlog)!=1 or lexlog[0].get('status')!='source_chart' or bridge is None:
    pp['refused']='lexical_context_or_bridge_unavailable';result['cases'].append(pp);save();continue
   reference=unpack(lexlog[0]['stock_pole'])
   # Slow stock-prep postlex control diagnoses the chart seam, independent of
   # whether branch-event map is physically feasible.
   log=[]
   with enter(core,q,m,None,bridge,chart,lex,'postlex',reference,log):pr=read(core,[case])
   assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
   pp['postlex']=dict(read=pr,prep=log)
   if codecs is None:
    pp['refused']='branch_preflight';result['cases'].append(pp);save();print(seed,case['id'],'branch_preflight',flush=True);continue
   with core.evaluation_context():anchor=anchor_run(core,q,m,'stock',codecs,prompt=case['test'])
   assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
   event=opportunities(anchor['frames']);pp['anchor']=anchor;pp['anchor_event_mask']=event.tolist()
   try:
    mapping=plan(codecs,event,support_version='Y467-trained-chart-event-full8',method='facet',min_active_facets=4);mapping.verify_trees(trees);trials=plans(mapping,q,m);pp['map']=dict(map_sha=mapping.map_sha,assignments=mapping.assignments,opportunities=mapping.opportunities)
   except ValueError as ex:
    pp['refused']='prospective_event_map_or_dose:'+str(ex);result['cases'].append(pp);save();print(seed,case['id'],pp['refused'],flush=True);continue
   for mode in ('event','neutral','sham'):
    log=[];r=None
    try:
     with enter(core,q,m,mapping,bridge,chart,lex,mode,reference,log,prepared=trials[mode]):r=read(core,[case])
    except BaseException as ex:
     if not log or log[-1].get('status')!='dose_refused_before_slot_delivery':raise
     assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
     pp['arms'].append(dict(mode=mode,status='dose_refused',reason=type(ex).__name__+': '+str(ex),prep=log));continue
    assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
    pp['arms'].append(dict(mode=mode,status='complete',read=r,prep=log))
   result['cases'].append(pp);save();print(seed,case['id'],pp['lexical']['baseline_reproduced'],pr['report']['rows'][0]['completed_correct'],[(a['mode'],a['status'],a.get('read',{}).get('report',{}).get('completed_correct')) for a in pp['arms']],flush=True)
  set_projector(core,B);assert state_hash(core)==bpin and rng_pin()==cap['B_rng_sha'] and clocks(core)==tuple(cap['B_clock']);result['B_restored_exact']=True;result['status']='complete';save()
 except BaseException as ex:result.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()
