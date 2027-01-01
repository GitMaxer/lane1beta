"""Independent exact checkpoint, causal decision/branch/full-vocab audit."""
import argparse,json,gc
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from collections import Counter
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import pair
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,compare_strict,digest,unpack
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge
from experiments.knowledge_core_unification.yellow.y467.audit import audit_read
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins
from experiments.knowledge_core_unification.yellow.y458.chart import transmit as lexical_transmit
from ziwago.organism.trainer_handoff import data_sha256
from .carrier import get_policy,issue,serialize,continuous,CONTROLS

def summarize(run):
 c=Counter();scores=[];events=[]
 for r in run['records']:
  z=r['receipt'];c.update(p['route_reason'] for p in z['decision']['pred']);scores.extend(p['score'] for p in z['decision']['pred']);events.extend(z['events']);c['actual_events']+=sum(z['events']);c['qualified']+=sum(z['qualified']);c['accepted']+=sum(p['accepted'] for p in z['decision']['pred'])
 sc=np.asarray(scores);ev=np.asarray(events,bool)
 return dict(status=run['status'],physical_ticks=run['physical_ticks'],route_ticks=run['route_ticks'],tail_ticks=run['tail_ticks'],spent=run['spent'],cursor=run['cursor'],counts=dict(c),score_min=float(sc.min()),score_max=float(sc.max()),event_score_max=float(sc[ev].max()) if ev.any() else None,field={k:v for k,v in run['field'].items() if k!='values'})

def run_audit(file,assets,native_dir,math_dir,policy_path):
 raw=file.read_bytes();x=json.loads(raw);seed=x['seed'];base=dict(seed=seed,raw_sha=sha256(raw).hexdigest(),status=x['status'],cases=[])
 assert x['status']=='complete' and x['B_restored_exact']
 capfile=native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((native_dir/f'eval_{seed}_chart.json').read_text());w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,assets,w,m)
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  p=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=p['A'],p['B'];cand=torch.load(math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha']==x['D_sha'] and chart.map_sha==x['source_chart_sha'];set_projector(core,D);dpin=state_hash(core);assert dpin==x['D_rest_sha'] and rng_pin()==x['D_rng_sha'];del A,p,cand,D;gc.collect()
  bridge=Bridge.fit(chart,lex,m);policy=get_policy(policy_path);assert bridge.sha==x['bridge_sha'] and policy.identity==x['policy_pin'];trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];codecs=pair(trees,pos);assert json.loads(json.dumps([asdict(c) for c in codecs]))==x['codecs']
  ticks=attempts=score_rows=0
  def plan_for(q):return make_plan(q.packet.h().reshape(2,128),codecs,packet_pin=q.packet.source_pin,policy_pin=policy.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5)
  def check(q,plan,run):
   rec=issue(q,m,codecs,trees,plan,policy,run);assert serialize(rec)==run['field'];return rec
  if 'availability_preflight' in x:
   pr=x['availability_preflight'];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',pr['source'],'patient'));plan=plan_for(q);assert json.loads(json.dumps(asdict(plan)))==pr['plan'];check(q,plan,pr['carrier']);base['preflight']=summarize(pr['carrier']);ticks+=pr['carrier']['physical_ticks']
   if 'prospective_refusal' in x:
    assert not x['cases'] and pr['accepted']==0 and base['preflight']['counts']['accepted']==0 and ticks==64
    base.update(prospective_refusal=x['prospective_refusal'],physical_ticks=ticks,native_attempts=0,score_rows=0);return base
  for p,case in zip(x['cases'],held,strict=True):
   assert p['case']==json.loads(json.dumps(case));q=QualifiedPacket.issue(m,(*HOME,'sense','agent',case['source'],'patient'));plan=plan_for(q);assert json.loads(json.dumps(asdict(plan)))==p['plan'];lr=p['lexical']['read'];l=audit_read(lr,dpin);l.update(raw_margins(lr,core,case));ticks+=l['ticks'];attempts+=1;score_rows+=len(lr['rows']);assert [r['scores_sha'] for r in lr['rows']]==[r['scores_sha'] for r in ev['arms']['direct_margin']['rows'] if r['id']==case['id']] and l['correct'];rec=dict(id=case['id'],phase=case['phase'],lexical=l,arms={});base['cases'].append(rec);arm_runs={};ref=None
   for a in p['arms']:
    mode=a['mode'];run=a['carrier'][0];r=check(q,plan,run);arm_runs[mode]=run;rd=audit_read(a['read'],dpin);rd.update(raw_margins(a['read'],core,case));ticks+=rd['ticks'];attempts+=1;score_rows+=len(a['read']['rows']);tl=a['transport'][0];stock=torch.from_numpy(unpack(tl['stock_pole']).copy());y=stock;meta=None
    if mode in ('stock_shadow','carrier_lexical'):
     y,meta=lexical_transmit(core,lex,chart,m,case['test'],stock)
     if mode=='carrier_lexical' and r.status=='qualified_online_support':ref=stock.numpy().copy()
    elif tl['meta'] is not None:y,meta=continuous(bridge,stock,r,plan,chart,lex,m,q,ref,control=mode)
    assert np.array_equal(y.numpy(),unpack(tl['actual_pole'])) and meta==tl['meta'];rec['arms'][mode]=dict(**rd,carrier=summarize(run),transport=tl['meta'] is not None,field_transport=tl['meta'] is not None and mode in ('measured','mask_only','neutral'),stock_pole_exact=tl['stock_pole']['sha']==p['lexical']['transport'][0]['stock_pole']['sha'],first_row_exact=a['read']['rows'][0]['x']['sha']==lr['rows'][0]['x']['sha'])
   ref=arm_runs['carrier_lexical'];rr={'rows':[v['receipt'] for v in ref['records']]};comparisons={}
   for mode in ('measured','mask_only','neutral','sham'):
    v=arm_runs[mode];s=compare_strict(rr,{'rows':[z['receipt'] for z in v['records']]});s.update(physical_window_match=v['physical_ticks']==ref['physical_ticks'],carrier_end_match=v['carrier_end_sha']==ref['carrier_end_sha'],carrier_rng_match=v['carrier_rng']==ref['carrier_rng']);assert s==p['strict'][mode];comparisons[mode]={k:v for k,v in s.items() if k!='checks'}
   rec['strict']=comparisons
  base.update(physical_ticks=ticks,native_attempts=attempts,score_rows=score_rows);return base
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[run_audit(f,a.assets,a.native_dir,a.math_dir,a.policy) for f in a.inputs];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False))
