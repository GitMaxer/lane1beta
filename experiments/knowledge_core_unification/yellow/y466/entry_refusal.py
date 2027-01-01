"""Exercise actual native generation entry with append-chart invalid admissions.
Dedicated exact B-rest receiver, no physics executed, no synthetic EOS.
"""
import argparse,json,gc
from pathlib import Path
import torch
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from .capture import fixture,make_core,route,refusal,key
from experiments.knowledge_core_unification.yellow.y464.append_chart import append,requalify

def run(c,assets,p):
 seed=c['seed'];body,m,states,sources,_,_=fixture(seed);core,lex,chartA=make_core(seed,assets,m,sources);B=sources[1]['id'];A=sources[0]['id'];record(body,'obs-'+B,B,states[B]);m2=m.refresh();chartB=append(requalify(chartA,core,lex,m2),core,lex,m2,key(B));assert chartB.map_sha==c['chart_sha']
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(p,weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect();assert state_hash(core)==c['B_rest_sha'] and clocks(core)==tuple(c['B_clock']) and rng_pin()==c['B_rng_sha']
  session=dict(chart=chartB,memory=m2,reserved=[A,B]);trace=[];out=[]
  def ask(prompt):return core.pure_neural_generate_response(prompt,max_tokens=3,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False)
  with route(core,lex,session,trace):
   out.append(refusal(core,'native_generate_unknown_literal',lambda:ask('Report measurement of source unknown-999.')))
   out.append(refusal(core,'native_generate_ambiguous_literal',lambda:ask(f'Report {A} and {B}.')))
   session['chart']=chartA
   try:out.append(refusal(core,'native_generate_stale_chart',lambda:ask(sources[0]['held'][0])))
   finally:session['chart']=chartB
   session['memory']=m
   try:out.append(refusal(core,'native_generate_stale_memory',lambda:ask(sources[0]['held'][0])))
   finally:session['memory']=m2
  assert not trace and state_hash(core)==c['B_rest_sha'];return dict(seed=seed,native_entry_refusals=out,zero_physical_ticks=True,no_transport_calls=True,rollback_exact=True)
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(json.loads(a.capture.read_text()),a.assets,a.capture.with_suffix('.B_rest_local.pt')),indent=2,allow_nan=False)+'\n')
