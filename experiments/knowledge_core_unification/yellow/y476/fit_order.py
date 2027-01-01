"""Preregistered neutral carrier order selection on old/new FIT only, no held calls."""
import argparse,json,gc
from pathlib import Path
import torch
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import read,set_projector
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core,route
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge
if __package__:
 from .carrier import collect,first_three,enter,ORDERS
else:
 from carrier import collect,first_three,enter,ORDERS

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=27561
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());w,m,sources,fits,_=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m)
 x=dict(seed=seed,scope='FIT only: predeclared 3 neutral orders, each fixed24, select first full event capacity plus old2/new2 exact complete FIT responses; no held calls',orders=ORDERS,fit=fits,baselines=[],candidates=[])
 def save():a.out.write_text(json.dumps(x,allow_nan=False))
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha'];set_projector(core,D);dpin=state_hash(core);drng=rng_pin();dclock=clocks(core);x['D_rest_sha']=dpin;del A,D,pair,cand;gc.collect()
  bridge=Bridge.fit(chart,lex,m);trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos));refs={}
  for case in fits:
   lg=[]
   with route(core,lex,chart,m,'source_chart',lg):r=read(core,[case],fit=True)
   assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
   refs[case['id']]=unpack(lg[0]['stock_pole']);x['baselines'].append(dict(case=case,read=r,transport=lg));save()
  selected=None
  for i,order in enumerate(ORDERS):
   q0=QualifiedPacket.issue(m,(*HOME,'sense','agent',fits[0]['source'],'patient'));alog=[]
   with core.evaluation_context():collect(core,q0,m,codecs,alog,order=order)
   assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
   ar=alog[0];rr=dict(index=i,order=order,anchor=ar,capacity=False,fit_reads=[])
   try:op=first_three(ar['run']['frames']);mp=plan(codecs,op,support_version='Y476-fit-only-alternate-order',method='facet',min_active_facets=4);rr.update(capacity=True,map_sha=mp.map_sha,opportunities=op.tolist())
   except ValueError as ex:rr['capacity_refused']=str(ex)
   for case in fits:
    q=QualifiedPacket.issue(m,(*HOME,'sense','agent',case['source'],'patient'));cl=[];tl=[]
    with enter(core,q,m,codecs,None,bridge,chart,lex,'extra_lexical',refs[case['id']],cl,tl,order=order):r=read(core,[case],fit=True)
    assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
    rr['fit_reads'].append(dict(case=case,read=r,carrier=cl,transport=tl))
   rr['fit_old_correct']=sum(v['read']['report']['completed_correct'] for v in rr['fit_reads'] if v['case']['phase']=='A');rr['fit_new_correct']=sum(v['read']['report']['completed_correct'] for v in rr['fit_reads'] if v['case']['phase']=='B');rr['admitted']=bool(rr['capacity'] and rr['fit_old_correct']==2 and rr['fit_new_correct']==2)
   if selected is None and rr['admitted']:selected=i
   x['candidates'].append(rr);save();print('FIT',i,rr['capacity'],rr['fit_old_correct'],rr['fit_new_correct'],rr['admitted'],flush=True)
  x['selected_order']=selected;x['status']='complete';set_projector(core,B);assert state_hash(core)==cap['B_rest_sha'];save()
 finally:core.close()
if __name__=='__main__':main()
