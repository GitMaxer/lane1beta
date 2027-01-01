"""Bounded generalized exact same-current positive-afferent search for one
original whole facet with 1–4 positive physical channels. Y619 arithmetic
and explicit map verifier unchanged, no native authority or actuation."""
from fractions import Fraction as F
from itertools import permutations
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack
from experiments.knowledge_core_unification.yellow.y618.lattice import Q,MAX_U,need,stamp,pair,f,ceil,floor,options
from experiments.knowledge_core_unification.yellow.y619.mapping import MAX_BRANCHES,MAX_WORK,MAX_BITSET_UNITS,positive_entries,offers,exact_best,typed_map

def solve_mode(tree,base,target,channels,src_scope,scale,branch_tol,full_pending,remaining_global,mode,*,source_tol=1e-4,allow_global_slack_diagnostic=False):
 """Same-branch first, then explicit bounded branch assignment permutation.
 Strict mode seeks identical old sum then nonincrease whole pending nominal.
 Optional separate diagnostic may consume existing global slack (never new
 budget); never conflate with strict nonincrease nominal result.
 """
 need(mode in ('same_physical_branch','permute_same_branch_set') and 1<=len(channels)<=MAX_BRANCHES and len(set(c['branch'] for c in channels))==len(channels) and len({tuple(c['fact']) for c in channels})==len(channels),'bounded exact one-to-four literal current facts on distinct original branches');a=np.asarray(base);q0=np.asarray(target);need(a.dtype==q0.dtype==np.float32 and a.size==q0.size and np.isfinite(a).all() and np.isfinite(q0).all() and np.all(q0>=0),'actual finite FP32 current native base and original nominal target');q=q0.ravel();av=a.ravel();orig=q0.tobytes();entries=positive_entries(tree);old_br=tuple(c['branch'] for c in channels);old_total=0;need(set(c['electrode'] for c in channels)==set(map(int,np.flatnonzero(q>0))),'exact original positive current support')
 for c in channels:
  e=c['electrode'];b=c['branch'];gain=f(c['gain']);need(any(ee==e and gg==gain for ee,gg in entries[b]),'original literal electrode/gain belongs to actual native masked branch');u=f(q[e])*Q;need(u.denominator==1 and u>0 and int(u)==c['old_units'],'original Q22 nominal pin');old_total+=int(u)
 need(old_total<=full_pending<=remaining_global,'original whole pending nominal <= actual global remaining');cap=remaining_global-(full_pending-old_total) if allow_global_slack_diagnostic else old_total;need(cap>=old_total,'unchanged original global cap');scale=f(scale);tol=f(branch_tol);src=f(source_tol)*scale
 # Exact per-fact/branch/electrode possibilities precomputed, no native
 # calls or source response outcome use. All factual amplitudes actual.
 combos=(old_br,) if mode=='same_physical_branch' else tuple(permutations(old_br));cache={};rows=[];unknown=False
 for i,c in enumerate(channels):
  for b in sorted(set(x[i] for x in combos)):
   vals,rr,unk=offers(av,c,b,entries,scale,tol,src,cap);cache[i,b]=vals;unknown|=unk;rows.append(dict(fact=list(c['fact']),branch=b,options=rr,exact_distinct_units=len(vals),minimum_units=min(vals) if vals else None,unknown=unk))
 plans=[];work=0
 # Strict same-total first, regardless of optional existing slack audit.
 limits=[old_total] if cap==old_total else [old_total,cap]
 best=None;strict_same=False;min_known=None
 for limit in limits:
  found=[]
  for bs in combos:
   lists=[cache[i,b] for i,b in enumerate(bs)];mins=[min(x) for x in lists] if all(lists) else None;lower=sum(mins) if mins is not None else None
   if lower is not None:min_known=lower if min_known is None else min(min_known,lower)
   if lower is None or lower>limit:plans.append(dict(branch_assignment=list(bs),cap=limit,min_exact_units=lower,status='empty_exact_channel' if lower is None else 'proved_lower_bound_exceeds_cap'));continue
   candidate,w,unk,lb=exact_best(lists,limit,max(1,MAX_WORK-work));work+=w;unknown|=unk;plans.append(dict(branch_assignment=list(bs),cap=limit,min_exact_units=lb,status='bounded_unknown' if unk else 'exact_feasible' if candidate is not None else 'no_total_feasible',best_units=candidate['total'] if candidate else None))
   if candidate is not None:found.append((bs,candidate))
   if work>MAX_WORK:unknown=True;break
  if found:
   # Prefer identical old total, otherwise nonincrease closest total. If
   # diagnostic slack required choose smallest increase (recompute minima)
   # rather than target the highest unused slack. No broad utility claim.
   if limit==old_total:best=min(found,key=lambda z:(-z[1]['total'],z[1]['cost'],z[0],z[1]['assignment']));strict_same=best[1]['total']==old_total
   elif best is None:
    mins=[]
    for bs,candidate in found:
     ass=[];cost=F(0)
     for i,b in enumerate(bs):
      u=min(cache[i,b]);c0,e,gg=cache[i,b][u];ass.append((i,u,e,gg));cost+=c0
     mins.append((bs,dict(total=sum(z[1] for z in ass),cost=cost,assignment=ass)))
    best=min(mins,key=lambda z:(z[1]['total'],z[1]['cost'],z[0],z[1]['assignment']))
  if best is not None or work>MAX_WORK:break
 typed=None;min_typed=None
 if not unknown:
  minima=[]
  for bs in combos:
   lists=[cache[i,b] for i,b in enumerate(bs)]
   if any(not opts for opts in lists):continue
   ass=[];cost=F(0)
   for i,opts in enumerate(lists):
    u=min(opts);c0,e,gg=opts[u];ass.append((i,u,e,gg));cost+=c0
   mt=sum(z[1] for z in ass)
   if mt<=cap:minima.append((mt,cost,bs,ass))
  if minima:
   mt,cost,bs,ass=min(minima,key=lambda z:(z[0],z[1],z[2],z[3]));min_typed=typed_map(tree,a,q0,src_scope,channels,bs,ass,scale,tol,src,full_pending,remaining_global,mode);need(min_typed['new_current_units']==mt==min_known,'exact globally minimum represented mass across complete branch assignment/positive electrode sets')
 if best is not None:
  bs,c=best;typed=typed_map(tree,a,q0,src_scope,channels,bs,c['assignment'],scale,tol,src,full_pending,remaining_global,mode)
 need(q0.tobytes()==orig,'unchanged original nominal plan input')
 return stamp(dict(mode=mode,status='bounded_unknown' if unknown else 'explicit_nominal_candidate_only' if typed is not None else 'proved_no_exact_mapping_under_cap',exact_identical_total_feasible=None if unknown and not strict_same else strict_same,exact_nonincrease_total_feasible=None if unknown and (typed is None or typed['new_current_units']>old_total) else bool(typed is not None and typed['new_current_units']<=old_total),scope=src_scope,old_current_units=old_total,old_full_pending_units=full_pending,remaining_global_units=remaining_global,search_cap_current_units=cap,positive_options=rows,branch_permutation_count=len(combos),assignment_bounds=plans,minimum_known_exact_total_units=min_known,work=work,nominal_candidate=typed,minimum_mass_nominal_candidate=min_typed,existing_global_slack_diagnostic_only=allow_global_slack_diagnostic,old_plan_unchanged=True,old_radius16_unchanged=True,physical_authority=False))


def choose_mapping(tree,base,target,channels,scope,scale,branch_tol,full_pending,remaining_global):
 """Fixed nominal equality priority then nonincrease; same physical branch
 assignment preferred given equal total. Unknown relevant region always
 refuses. No slack consumption, no new branch, no post-physical outcome
 selection. Only exact current old-stock zero-dose base seen by caller.
 """
 first=solve_mode(tree,base,target,channels,scope,scale,branch_tol,full_pending,remaining_global,'same_physical_branch')
 if first['status']=='bounded_unknown':return stamp(dict(status='bounded_unknown_refusal',first=first,second=None,candidate=None,physical_authority=False))
 if first['exact_identical_total_feasible']:
  candidate=first['nominal_candidate'];return stamp(dict(status='exact_typed_nominal_candidate_only',first=first,second=None,candidate=candidate,physical_authority=False))
 second=solve_mode(tree,base,target,channels,scope,scale,branch_tol,full_pending,remaining_global,'permute_same_branch_set')
 if second['status']=='bounded_unknown':return stamp(dict(status='bounded_unknown_refusal',first=first,second=second,candidate=None,physical_authority=False))
 opts=[r['nominal_candidate'] for r in (first,second) if r['nominal_candidate'] is not None]
 if not opts:return stamp(dict(status='proved_no_exact_typed_mapping',first=first,second=second,candidate=None,physical_authority=False))
 # Existing nominal equality-first objective of Y619. On equal mass use
 # unchanged branch assignment, then deterministic exact solver witness.
 best=max(opts,key=lambda x:(x['new_current_units'],x['mode']=='same_physical_branch'))
 need(best['new_current_units']<=best['old_current_units'] and best['new_full_pending_units']<=best['old_full_pending_units']<=remaining_global,'whole pending exact immutable budget, no slack/nominal growth')
 return stamp(dict(status='exact_typed_nominal_candidate_only',first=first,second=second,candidate=best,physical_authority=False))
