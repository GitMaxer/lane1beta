"""Separate alternative exact nominal worst-literal-error minimax at the
existing Y619/Y623 equality-first chosen integer mass. No change to old
candidate or native authority. Y631 actual preview guard still mandatory.
"""
from fractions import Fraction as F
from itertools import permutations
from math import isqrt
import numpy as np
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y618.lattice import f,pair,Q
from experiments.knowledge_core_unification.yellow.y619.mapping import MAX_WORK,MAX_BITSET_UNITS,positive_entries,offers,typed_map
from experiments.knowledge_core_unification.yellow.y623.search import choose_mapping
from experiments.knowledge_core_unification.yellow.y628.relative import exact_best_relative

def _sqrt_exact(x):
 a=isqrt(x.numerator);b=isqrt(x.denominator);need(a*a==x.numerator and b*b==x.denominator,'exact rational square from literal amplitude error');return F(a,b)

def _witness_worst(lists,assignment):
 need(len(lists)==len(assignment)>0,'complete minimax witness coordinates')
 return max(lists[i][u][0] for i,u,e,g in assignment)

def minimax_at_total(assignments,total,baseline_upper,work_budget=MAX_WORK):
 """Independent exact monotone threshold test at one fixed selected mass.
 `assignments` ordered `(branch_tuple, per-channel options)`; options store
 per-unit best absolute-error squared + electrode/gain witness as Y619.
 `baseline_upper` is known feasible worst squared error from original exact
 witness. Global total shift bitsets and original absolute cap unchanged.
 Unknown at relevant threshold refuses any new minimax selection. Final
 deterministic tie: unchanged assignment first (provided by input order),
 then exact lex branch/option order. No claim global sum-squared minimum.
 """
 need(assignments and type(total) is int and 0<total<=MAX_BITSET_UNITS and isinstance(baseline_upper,F) and baseline_upper>=0 and type(work_budget) is int and 0<=work_budget<=MAX_WORK,'fixed exact total and existing bounded search domain');n=len(assignments[0][1]);need(1<=n<=4 and all(len(bs)==len(opts)==n and len(set(bs))==n for bs,opts in assignments),'same fixed original branch cardinality and unique assignments');thresholds=sorted({baseline_upper}|{x[0] for _,opts in assignments for ch in opts for x in ch.values() if x[0]<=baseline_upper});need(thresholds[-1]==baseline_upper and all(isinstance(e,F) and e>=0 for e in thresholds),'exact rational squared threshold set');work=0;queries=0;trace=[]
 def feasible(threshold,collect=False):
  nonlocal work,queries
  queries+=1;valid=[];tried=0
  for index,(bs,opts) in enumerate(assignments):
   filtered=[{u:v for u,v in ch.items() if v[0]<=threshold} for ch in opts];tried+=1
   # Preserve old absolute cap and exact old counted-work behavior via
   # relative solver; aggregate new optimization cap, not per-query reset.
   r,w,unk,lb=exact_best_relative(filtered,total,max(0,work_budget-work));work+=w
   if unk or work>work_budget:trace.append(dict(threshold=pair(threshold),tested_assignments=tried,status='bounded_unknown',work=work));return None
   if r is not None and r['total']==total:
    need(_witness_worst(opts,r['assignment'])<=threshold,'exact threshold witness and fixed total');valid.append((index,bs,r))
    if not collect:trace.append(dict(threshold=pair(threshold),tested_assignments=tried,status='feasible',work=work));return True
  trace.append(dict(threshold=pair(threshold),tested_assignments=tried,status='feasible' if valid else 'infeasible',work=work));return valid if collect else bool(valid)
 lo=0;hi=len(thresholds)-1
 while lo<hi:
  mid=(lo+hi)//2;ok=feasible(thresholds[mid])
  if ok is None:return dict(status='bounded_unknown_refusal',best_squared=None,witness=None,work=work,queries=queries,trace=trace)
  if ok:hi=mid
  else:lo=mid+1
 best=thresholds[lo]
 # Baseline is already exact feasible at its own upper bound; if no better
 # threshold exists, retain original candidate rather than unnecessary tie.
 if best==baseline_upper:return dict(status='no_strict_gain_keep_original',best_squared=best,witness=None,work=work,queries=queries,trace=trace)
 options=feasible(best,collect=True)
 if options is None:return dict(status='bounded_unknown_refusal',best_squared=None,witness=None,work=work,queries=queries,trace=trace)
 need(options,'complete nonempty optimal threshold witness');index,bs,r=min(options,key=lambda x:(x[0],x[1],tuple((a[1],a[2]) for a in x[2]['assignment'])));need(_witness_worst(assignments[index][1],r['assignment'])==best,'strict minimax exact optimum and deterministic witness');return dict(status='strict_nominal_minimax_gain',best_squared=best,witness=dict(branches=bs,assignment=r['assignment'],total=total,index=index),work=work,queries=queries,trace=trace)

def _worst(typed,channels,scale):
 byfact={tuple(c['fact']):c for c in channels};need(len(byfact)==len(typed['entries']),'exact literal original scope');vals=[]
 for x in typed['entries']:
  c=byfact[tuple(x['fact'])];a=F(x['u'],Q)*F(*x['new_gain_exact']);fact=f(c['value'])*scale;vals.append(abs(a-fact))
 return max(vals)

def alternative(tree,base,target,channels,scope,scale,branch_tol,full_pending,remaining_global,baseline=None):
 """Separate nominal candidate generator, never substitutes the incumbent
 or consumes native result. Fixed original exact mass and unchanged factual
 tolerance, source h and observed current base. Candidate math only.
 """
 old=choose_mapping(tree,base,target,channels,scope,scale,branch_tol,full_pending,remaining_global);need(baseline is None or old['sha']==baseline['sha'],'exact original Y623 incumbent complete search proof');inc=old['candidate'];common=dict(original_search_sha=old['sha'],original_candidate_sha=inc['sha'] if inc else None,physical_authority=False,production_activation=False,actual_literal_preview_guard_required=True,original_candidate_unchanged=True)
 if inc is None:return stamp(dict(common,status='original_no_candidate_or_unknown_refusal',alternative=None))
 body(inc);total=inc['new_current_units'];oldtotal=inc['old_current_units'];need(oldtotal<=full_pending<=remaining_global and 0<total<=oldtotal and inc['new_full_pending_units']<=inc['old_full_pending_units'],'fixed original chosen mass/remaining global');sf=f(scale);tol=f(branch_tol);src=f(1e-4)*sf;olderr=_worst(inc,channels,sf);olderr_sq=olderr**2;need(float(olderr/sf)==inc['nominal_source_error_max'],'exact original worst nominal source error witness');work0=old['first']['work']+(old['second']['work'] if old['second'] is not None else 0);left=max(0,MAX_WORK-work0);common.update(original_chosen_Q22=total,original_old_nominal_Q22=oldtotal,original_worst_literal_error=pair(olderr/sf),original_worst_literal_headroom=pair(f(1e-4)-olderr/sf),original_counted_work=work0,additional_work_budget=left)
 if left==0:return stamp(dict(common,status='bounded_unknown_minimax_work_guard',alternative=None))
 actual=np.asarray(base,dtype='f4').ravel();old_br=tuple(c['branch'] for c in channels);entries=positive_entries(tree);cache={};unknown=False
 # Same old integer domain cap oldtotal; any relevant unenumerated option
 # refuses. No wider branch set, no consumed slack, no threshold relaxation.
 for i,c in enumerate(channels):
  for b in sorted(old_br):
   vals,_,unk=offers(actual,c,b,entries,sf,tol,src,oldtotal);cache[i,b]=vals;unknown|=unk
 if unknown:return stamp(dict(common,status='bounded_unknown_minimax_option_guard',alternative=None))
 # The original exact witness must itself belong to the independently
 # regenerated allowed option lists, ensuring the upper threshold is
 # genuinely feasible in this identical domain before binary search.
 inc_byfact={tuple(x['fact']):x for x in inc['entries']};inc_cost=[];inc_units=[]
 for i,ch in enumerate(channels):
  x=inc_byfact[tuple(ch['fact'])];vals=cache[i,x['new_branch']];u=x['u'];gain=F(*x['new_gain_exact']);need(u in vals and vals[u][1:]==(x['new_electrode'],gain),'incumbent exact allowed per-unit positive afferent option retained');inc_cost.append(vals[u][0]);inc_units.append(u)
 need(sum(inc_units)==total and max(inc_cost)==olderr_sq,'original exact known feasible upper threshold')
 branches=(old_br,)+tuple(x for x in sorted(permutations(old_br)) if x!=old_br);assignments=[(bs,[cache[i,b] for i,b in enumerate(bs)]) for bs in branches];r=minimax_at_total(assignments,total,olderr_sq,left);summary=dict(status=r['status'],counted_work=r['work'],threshold_queries=r['queries'],trace=r['trace'],exact_best_squared=pair(r['best_squared']) if r['best_squared'] is not None else None);common['optimization']=summary
 if r['status']=='bounded_unknown_refusal':return stamp(dict(common,status='bounded_unknown_minimax_work_guard',alternative=None))
 best=_sqrt_exact(r['best_squared']);need(best<=olderr,'minimax at fixed exact known feasible original total');common.update(best_worst_literal_error=pair(best/sf),best_worst_literal_headroom=pair(f(1e-4)-best/sf),strict_error_reduction=pair((olderr-best)/sf))
 if r['status']=='no_strict_gain_keep_original':return stamp(dict(common,status=r['status'],alternative=None))
 wit=r['witness'];bs=wit['branches'];mode='same_physical_branch' if bs==old_br else 'permute_same_branch_set';alt=typed_map(tree,np.asarray(base),np.asarray(target),scope,channels,bs,wit['assignment'],sf,tol,src,full_pending,remaining_global,mode);need(alt['new_current_units']==inc['new_current_units']==total and alt['new_full_pending_units']==inc['new_full_pending_units'] and _worst(alt,channels,sf)==best<olderr and alt['sha']!=inc['sha'] and alt['entries']!=inc['entries'],'distinct strict minimax nominal map at identical chosen mass/budget/source, no native claim');return stamp(dict(common,status='strict_nominal_minimax_alternative_only',alternative_target_bytes_changed=alt['new_target']['sha']!=inc['new_target']['sha'],alternative=alt))
