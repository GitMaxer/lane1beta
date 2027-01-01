"""Frozen Y504 native projector, actual source-qualified 8/24 physical carriers."""
import argparse,json,gc,math
from pathlib import Path
import numpy as np,torch
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import read,set_projector
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge
from experiments.knowledge_core_unification.yellow.y476.carrier import collect as collect24,first_three,JointRefusal as Refusal24
from experiments.knowledge_core_unification.yellow.y476.joint import prepare_joint as plan24,serial
from experiments.knowledge_core_unification.yellow.y478.support_lane import build,coords
from experiments.knowledge_core_unification.yellow.y479.carrier import collect as collect8,enter as enter8,JointRefusal as Refusal8
from experiments.knowledge_core_unification.yellow.y479.joint import prepare_joint as plan8
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core,route
from experiments.knowledge_core_unification.yellow.y515.carrier24 import enter as enter24
MODES=('extra_lexical','carrier_lexical','measured','mask_only','neutral','sham')

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--robust',type=Path,required=True);p.add_argument('--robust-raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=27561
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());rr=json.loads(a.robust_raw.read_text());assert rr['status']=='complete' and rr['seal']['fit_only'] and rr['seal']['held_candidates_not_tuned'];w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m)
 result=dict(seed=seed,scope='exact frozen Y504 duration-invariant projector; actual fixed stock8 support-assisted positive-only and fixed24 full field; measured vs mask/neutral matched exact dose, no projector retuning',source_chart_sha=chart.map_sha,memory_generation=m.generation,held=held,cases=[],anchors={},status='running',robust_seal=rr['seal'])
 def save():a.out.write_text(json.dumps(result,allow_nan=False))
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha'];rc=torch.load(a.robust,weights_only=False,map_location='cpu');assert rc['D_sha']==data_sha256(D) and rc['seal']==rr['seal'];C=D.clone();C[:,rc['columns']]=rc['candidate_columns'];assert data_sha256(C)==rr['seal']['candidate_sha'];set_projector(core,C);cpin=state_hash(core);rp=rng_pin();clock=clocks(core);result.update(B_rest_sha=cap['B_rest_sha'],B_clock=clock,B_rng_sha=rp,D_sha=data_sha256(D),C_sha=data_sha256(C),C_rest_sha=cpin,C_rng_sha=rp);del A,D,C,pair,cand,rc;gc.collect()
  bridge=Bridge.fit(chart,lex,m);result['bridge_sha']=bridge.sha;trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos));result['codecs']=[c.__dict__ for c in codecs]
  q0=QualifiedPacket.issue(m,(*HOME,'sense','agent',held[0]['source'],'patient'));anchors={}
  for n,collector in ((8,collect8),(24,collect24)):
   lg=[]
   with core.evaluation_context():collector(core,q0,m,codecs,lg)
   assert state_hash(core)==cpin and rng_pin()==rp and clocks(core)==clock;anchors[n]=lg[0];result['anchors'][str(n)]=lg[0]
  try:mp24=plan(codecs,first_three(anchors[24]['run']['frames']),support_version='Y470-first3-own-zone-fixed24',method='facet',min_active_facets=4);mp24.verify_trees(trees);result['map24']=dict(map_sha=mp24.map_sha,assignments=mp24.assignments,opportunities=mp24.opportunities)
  except ValueError as ex:mp24=None;result['capacity24_refused']=str(ex)
  save();expected=rr['held']['robust']['rows']
  for case in held:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',case['source'],'patient'));pp=dict(case=case,source_pin=q.packet.source_pin,field_sha=q.packet.h_sha,panels={});tl=[]
   with route(core,lex,chart,m,'source_chart',tl):lr=read(core,[case])
   assert state_hash(core)==cpin and rng_pin()==rp and clocks(core)==clock and len(tl)==1 and tl[0]['source_pin']==q.packet.source_pin
   original=next(v for v in expected if v['case']['id']==case['id'] and v['duration']==0);same=[v['scores_sha'] for v in lr['rows']]==[v['scores_sha'] for v in original['read']['rows']];assert same and lr['report']['completed_correct']==1
   pp['lexical']=dict(read=lr,transport=tl,exact_Y504=same);origref=unpack(tl[0]['stock_pole'])
   for n in (8,24):
    panel=dict(duration=n,arms=[]);pp['panels'][str(n)]=panel;mp=None;prepared=None
    try:
     if n==24:
      if mp24 is None:raise ValueError('full fixed24 capacity missing')
      mp=mp24;prepared=plan24(mp,q,m,anchors[n]['run'])
     else:
      op=opportunities(anchors[8]['run']['frames']);support=coords(q,m);mask=np.zeros_like(op)
      for z,positive in enumerate(support):
       needed=math.ceil(len(positive)/BranchCodec.fit(trees[z],positive).k);idx=np.flatnonzero(op[:,z].any(1))[:needed];mask[idx,z]=op[idx,z]
      mp=build(q,m,trees,mask);panel['support_plan']=dict(map_sha=mp.map_sha,positive=mp.positive,declared_structural_zeros=256-sum(map(len,mp.positive)),assignments=mp.temporal.assignments,opportunities=mp.temporal.opportunities);prepared=plan8(mp,q,m,trees,anchors[n]['run'])
     panel['joint_plan']=serial(prepared)
     if not prepared['feasible']:raise ValueError('joint preflight unavailable')
    except ValueError as ex:panel['refused']=str(ex);prepared=None
    matched_ref=None;enter=enter8 if n==8 else enter24;modes=MODES if prepared else ('extra_lexical',)
    for mode in modes:
     cl=[];tl=[];rd=None
     try:
      with enter(core,q,m,codecs if n==24 or mp is None or mode=='extra_lexical' else mp.temporal.codecs,mp,bridge,chart,lex,mode,origref,cl,tl,prepared=None if mode=='extra_lexical' else prepared,matched_reference=matched_ref):rd=read(core,[case])
     except (Refusal24,Refusal8) as ex:
      assert state_hash(core)==cpin and rng_pin()==rp and clocks(core)==clock;panel['arms'].append(dict(mode=mode,status='joint_refused',reason=str(ex),carrier=cl,transport=tl));continue
     assert state_hash(core)==cpin and rng_pin()==rp and clocks(core)==clock
     if mode=='carrier_lexical' and len(tl)==1 and 'stock_pole' in tl[0] and cl[0]['exact_realized']:matched_ref=unpack(tl[0]['stock_pole'])
     same=None
     if mode=='extra_lexical':
      ref=next(v for v in expected if v['case']['id']==case['id'] and v['duration']==n);same=[v['scores_sha'] for v in rd['rows']]==[v['scores_sha'] for v in ref['read']['rows']];assert same
     panel['arms'].append(dict(mode=mode,status='complete',read=rd,carrier=cl,transport=tl,exact_Y504=same));print(n,case['id'],mode,rd['report']['rows'][0]['observed_output'],rd['report']['completed_correct'],flush=True)
   result['cases'].append(pp);save()
  set_projector(core,B);assert state_hash(core)==cap['B_rest_sha'];result['status']='complete';save()
 finally:core.close()
if __name__=='__main__':main()
