"""Independent FIT-only selection audit; never reads held outcome records."""
import argparse,json,gc
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y458.chart import transmit
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge
from experiments.knowledge_core_unification.yellow.y467.audit import audit_read
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins,physical_window
if __package__:
 from .carrier import ORDERS,first_three,context_delta
else:
 from carrier import ORDERS,first_three,context_delta

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.input.read_bytes();x=json.loads(raw);seed=x['seed'];assert x['status']=='complete' and tuple(tuple(o) for o in x['orders'])==ORDERS
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());w,m,sources,fits,_=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m)
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A=pair['A'];cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==cand['candidate_sha'];set_projector(core,D);dpin=state_hash(core);assert dpin==x['D_rest_sha'];del A,D,pair,cand;gc.collect()
  bridge=Bridge.fit(chart,lex,m);trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos));expected={c['id'] for c in fits};refs={};ticks=0
  if {v['case']['id'] for v in x['baselines']}!=expected:raise ValueError('not full FIT-only inventory')
  for v in x['baselines']:
   case=v['case'];r=audit_read(v['read'],dpin);raw_margins(v['read'],core,case);ticks+=r['ticks'];refs[case['id']]=unpack(v['transport'][0]['stock_pole'])
  results=[];selected=None
  for i,c in enumerate(x['candidates']):
   if c['index']!=i or tuple(c['order'])!=ORDERS[i] or {v['case']['id'] for v in c['fit_reads']}!=expected:raise ValueError('candidate order or FIT inventory changed')
   anchor=c['anchor']['run'];physical_window(anchor,cap['B_clock'][0]);ticks+=24
   try:op=first_three(anchor['frames']);mp=plan(codecs,op,support_version='Y476-fit-only-alternate-order',method='facet',min_active_facets=4);capacity=True
   except ValueError:capacity=False
   if capacity!=c['capacity'] or capacity and mp.map_sha!=c['map_sha']:raise ValueError('FIT-only anchor map mismatch')
   scores={'A':0,'B':0};responses=[]
   for v in c['fit_reads']:
    case=v['case'];r=audit_read(v['read'],dpin);r.update(raw_margins(v['read'],core,case));ticks+=r['ticks'];physical_window(v['carrier'][0]['run'],cap['B_clock'][0]);tl=v['transport'][0];stock=torch.from_numpy(unpack(tl['stock_pole']).copy());y,md=transmit(core,lex,chart,m,case['train'],stock)
    if not np.array_equal(y.numpy(),unpack(tl['actual_pole'])) or md!=tl['meta'] or context_delta(bridge,stock,refs[case['id']])!=tl['original_context_delta']:raise ValueError('FIT-only chart transport mismatch')
    scores[case['phase']]+=int(r['correct']);responses.append(dict(case_id=case['id'],phase=case['phase'],**r))
   ok=bool(capacity and scores=={'A':2,'B':2})
   if (scores['A'],scores['B'],ok)!=(c['fit_old_correct'],c['fit_new_correct'],c['admitted']):raise ValueError('FIT-only criterion mismatch')
   if ok and selected is None:selected=i
   results.append(dict(index=i,order=c['order'],capacity=capacity,old=scores['A'],new=scores['B'],admitted=ok,responses=responses))
  if selected!=x['selected_order']:raise ValueError('selection not first prespecified admissible')
  a.out.write_text(json.dumps(dict(seed=seed,raw_sha=sha256(raw).hexdigest(),physical_ticks=ticks,selected_order=selected,results=results,scope='FIT only; no held read or selection'),indent=2,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
