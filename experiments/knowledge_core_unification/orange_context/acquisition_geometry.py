#!/usr/bin/env python3
"""Read-only numerical diagnosis on actual free *training-source* features.
No external fitting, held-out rows or inference from a missing response.
Pair swing bound uses last observed teacher norm budget as hypothetical
comparison on current feature, not a measured native update or certificate.
"""
import json,sys,math
from pathlib import Path
import numpy as np

def measure(x):
 wave=str(x['a_waves']);r=x['evaluations'][wave];pairs=[]
 for w in (0,1):
  a,b=(f'train-{c}-0-giver-{w}'for c in (0,1));ra,rb=r[a]['rows'][0],r[b]['rows'][0];u=np.asarray(ra['feature'],dtype=np.float64);v=np.asarray(rb['feature'],dtype=np.float64);nu=np.linalg.norm(u);nv=np.linalg.norm(v);cos=float(np.dot(u,v)/(nu*nv));ids=(a,b);result=dict(sources=ids,actual_physical_input_distinct=r[a]['mesh'][0]['input_sha']!=r[b]['mesh'][0]['input_sha'],full_scores_distinct=ra['scores_sha']!=rb['scores_sha'],actual_winners=[ra['winner'],rb['winner']],cosine=cos,residual_ratio=float(np.linalg.norm(u-v*(u@v)/(v@v))/nu),onset_target_margins=[ra['target_margin'],rb['target_margin']],target_minus_eos=[ra['target_minus_eos'],rb['target_minus_eos']])
  for sid,row,f,other in ((a,ra,u,v),(b,rb,v,u)):
   last=next(l for l in reversed(x['lessons'])if l['sid']==sid);local=last['credit'][0].get('local');residual=f-other*(f@other)/(other@other)
   if local:
    budget=local['certificate']['stock_budget'];result.setdefault('hypothetical_pair_bounds',[]).append(dict(source=sid,residual_norm=float(np.linalg.norm(residual)),previous_actual_teacher_budget=budget,one_update_pair_swing_bound=float(math.sqrt(2)*budget*np.linalg.norm(residual)),current_deficit=max(0.,-.0-row['target_margin']),requested_point1_deficit=max(0.,.1-row['target_margin'])))
  pairs.append(result)
 ons=np.stack([np.asarray(r[s]['rows'][0]['feature'],dtype=np.float64)for s in ('train-0-0-giver-0','train-1-0-giver-0')]);_,sv,V=np.linalg.svd(ons,full_matrices=False);q=V[sv>sv[0]*1e-7];stop=[]
 for sid in x['A']:
  if r[sid]['correct'] and len(r[sid]['rows'])==2:
   t=np.asarray(r[sid]['rows'][1]['feature'],dtype=np.float64);d=t-q.T@(q@t);stop.append(dict(source=sid,actual_stop_margin=r[sid]['rows'][1]['target_margin'],current_onset_span_rank=len(q),stop_residual_ratio=float(np.linalg.norm(d)/np.linalg.norm(t))))
 return dict(seed=x['seed'],wave=int(wave),training_sources_only=True,actual_onset_pairs=pairs,natural_successful_stop_rows=stop,interpretation='Observed query feature geometry and hypothetical bounded pair score movement only; not a new update or free-generation proof.')
if __name__=='__main__':print(json.dumps(measure(json.loads(Path(sys.argv[1]).read_text())),indent=2))
