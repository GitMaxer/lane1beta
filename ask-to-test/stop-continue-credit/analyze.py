"""Recompute scalar CE imbalance and separate physical readout vector pressure."""
import collections,gzip,json,statistics,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent
out={}
for seed in (109,127):
 pair={}
 for law in ('sgd','rmsprop','stop-gate','w-frozen','pairwise-energy'):
  path=ROOT/f'seed{seed}-{law}.jsonl.gz'
  if not path.exists():continue
  with gzip.open(path,'rt')as f:rows=list(map(json.loads,f))
  st={r['stage']:r for r in rows if r['stage']!='actual_stop_continue_credit'};cr=[r for r in rows if r['stage']=='actual_stop_continue_credit'];group={}
  for stop in (True,False):
   rr=[r for r in cr if r['stop']==stop];name='STOP' if stop else 'CONTINUE';g={}
   for field in ('scalar_CE_eos_vector','optimizer_effective_eos_vector','actual_eos_delta'):
    if rr:
     v=np.asarray([r[field]for r in rr],dtype=np.float64)
     g[field]={'sum_individual_norms':float(np.linalg.norm(v,axis=1).sum()),'norm_of_vector_sum':float(np.linalg.norm(v.sum(0)))}
   probs=[r['eos_prob_fp64']for r in rr];recalc=[math.exp(r['raw_score_eos']-r['raw_score_target']-r['target_nll_fp64']) for r in rr];assert np.allclose(probs,recalc,atol=1e-14,rtol=1e-12)
   group[name]={'n':len(rr),'sum_signed_eos_CE':sum(r['eos_signed_ce_error']for r in rr),'sum_abs_eos_CE':sum(abs(r['eos_signed_ce_error'])for r in rr),'sum_abs_shaped_eos_error':sum(abs(r.get('shaped_eos_error',r['eos_signed_ce_error']))for r in rr),'max_abs_shaped_error_norm_difference':max((abs(r['stock_error_l2']-r['shaped_error_l2'])for r in rr if 'stock_error_l2'in r),default=None),'sum_gated':sum(r['W_gate']for r in rr),'raw_eos_winner_count':sum(r['eos_winner']for r in rr),'raw_eos_winner_probabilities':[r['eos_prob_fp64']for r in rr if r['eos_winner']],'p_eos_range':[min(probs),max(probs)]if probs else None,'max_formula_native_difference':max((abs(x-r['eos_prob_native'])for x,r in zip(recalc,rr)),default=None),'vectors':g}
  den=group['CONTINUE']['sum_abs_eos_CE'];ratio=group['STOP']['sum_abs_eos_CE']/den if den else None
  res={}
  for stage in ('after_A','after_native_B'):
   if stage not in st:continue
   rr=st[stage]['rows'];res[stage]={}
   for fam in 'AB':
    fr=[r for r in rr if r['family']==fam];h=[r for r in fr if r['split']=='heldout'];ranks=[r['full_rank'][0]['rank']for r in fr if r['full_rank'][0]['rank']is not None];res[stage][fam]={'n':len(fr),'exact':sum(r['decision_ids']==[r['target'],50256]for r in fr),'heldout_n':len(h),'heldout_exact':sum(r['decision_ids']==[r['target'],50256]for r in h),'first_correct':sum(r['decision_ids'][:1]==[r['target']]for r in fr),'immediate_eos':sum(r['decision_ids']==[50256]for r in fr),'repeat_to_budget':sum(r['finish_reason']=='token_budget' and len(set(r['decision_ids']))==1 for r in fr),'median_rank':statistics.median(ranks)if ranks else None,'decisions':{r['case_id']:r['decision_ids']for r in fr}}
  pr=st.get('native_B_train',{});pair[law]={'status':st.get('summary',{}).get('status','partial'),'scored_count':len(cr),'scalar_abs_STOP_to_CONTINUE_ratio':ratio,'shaped_scalar_abs_STOP_to_CONTINUE_ratio':group['STOP']['sum_abs_shaped_eos_error']/group['CONTINUE']['sum_abs_shaped_eos_error'] if group['CONTINUE']['sum_abs_shaped_eos_error'] else None,'groups':group,'adequacy':st.get('train_only_adequacy'),'receipt':st.get('credit_receipt'),'physical_ticks':pr.get('physical_ticks'),'train_receipt':pr.get('training_receipt'),'pre':pr.get('before'),'post':pr.get('after'),'initial':st['start']['initial'],'A_fit_SHA':st.get('sphere_A_fit',{}).get('W_sha'),'summary':st.get('summary'),'results':res,'tick_addresses':[r['ticks']for r in cr]}
 if pair:
  if 'sgd'in pair:
   a=pair['sgd'];pair['matched_against_sgd']={law:{'initial_equal':a['initial']==b['initial'],'A_fit_equal':a['A_fit_SHA']==b['A_fit_SHA'],'pre_B_equal':a['pre']==b['pre'],'same_tick_addresses':a['tick_addresses']==b['tick_addresses'],'physical_ticks_equal':a['physical_ticks']==b['physical_ticks']}for law,b in pair.items()if law!='sgd'}
  out[str(seed)]=pair
print(json.dumps(out,indent=2,sort_keys=True))
