"""Detached actual existing positive-afferent alternatives and bounded
same-branch-set assignment permutations at one actual observed current base.
Explicit new typed current map; never bypass SparseCodec.verify or old plan.
"""
from fractions import Fraction as F
from itertools import permutations
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y618.lattice import Q,MAX_U,need,stamp,pair,f,ceil,floor,options
MAX_BRANCHES=4;MAX_WORK=3000000;MAX_BITSET_UNITS=2**24

def positive_entries(tree):
 w=tree.w_syn.detach().cpu().double().numpy();m=tree.mask.detach().cpu().numpy();need(w.shape==(tree.k,tree.d) and m.shape==(tree.d,) and np.isfinite(w).all(),'actual native positive afferent tree/mask')
 return {b:tuple((int(e),f(w[b,e])) for e in np.flatnonzero(m==b) if w[b,e]>1e-6) for b in range(tree.k)}

def cross_interval(old_u,old_gain,new_gain,fact,branch_tol,source_scaled_tol,cap):
 """Existing old nominal branch amplitude and literal fact tolerance with
 changed positive afferent, no radius change or source remapping semantics."""
 old=F(old_u,Q)*old_gain;strict=min(branch_tol,source_scaled_tol);lo=max(old-branch_tol,fact-strict);hi=min(old+branch_tol,fact+strict)
 return max(1,ceil(lo*Q/new_gain)),min(MAX_U,cap,floor(hi*Q/new_gain))

def offers(base,channel,branch,entries,scale,tol,src,cap):
 fact=f(channel['value'])*scale;old_gain=f(channel['gain']);old_u=channel['old_units'];vals={};rows=[];unknown=False
 for e,gain in entries[branch]:
  lo,hi=cross_interval(old_u,old_gain,gain,fact,tol,src,cap);oo,info=options(base[e],lo,hi);unknown|=oo is None
  rows.append(dict(electrode=e,gain_exact=pair(gain),interval=[lo,hi],actual_integer_count=info['candidate_count'],actual_exact_count=info['exact_count'],minimum_exact_units=min(oo) if oo else None,status=info['status'],parity_certificate=info.get('parity_certificate')))
  for u in oo or []:
   cost=(F(u,Q)*gain-fact)**2;item=(cost,e,gain);prev=vals.get(u)
   if prev is None or item<prev:vals[u]=item
 return vals,rows,unknown

def exact_best(lists,cap,work_budget=MAX_WORK):
 """Complete integer-reachability bitset, exact total priority then max
 feasible nonincrease. Reconstruct deterministic lex per-fact nominal error
 (not a globally minimum squared sum); all option units with multiple
 electrodes retain the least local literal amplitude error + electrode tie.
 """
 if any(not x for x in lists):return None,0,False,None
 mins=[min(x) for x in lists];min_total=sum(mins)
 if min_total>cap:return None,0,False,min_total
 if cap>MAX_BITSET_UNITS:return None,0,True,min_total
 n=len(lists);suffix=[0]*(n+1);suffix[n]=1;mask=(1<<(cap+1))-1;work=0
 for i in range(n-1,-1,-1):
  bits=0;later=suffix[i+1];minlater=sum(mins[i+1:]);maximum=cap-minlater
  for u in lists[i]:
   if u>maximum:continue
   work+=1
   if work>work_budget:return None,work,True,min_total
   bits|=(later<<u)&mask
  suffix[i]=bits
 if not suffix[0]:return None,work,False,min_total
 mass=suffix[0].bit_length()-1;remaining=mass;assign=[];cost=F(0)
 for i,opts in enumerate(lists):
  chosen=None
  for u,(er,e,gain) in sorted(opts.items(),key=lambda z:(z[1][0],z[0],z[1][1])):
   work+=1
   if work>work_budget:return None,work,True,min_total
   if u<=remaining and ((suffix[i+1]>>(remaining-u))&1):chosen=(i,u,e,gain);cost+=er;remaining-=u;break
  need(chosen is not None,'complete exact bitset witness reconstruction');assign.append(chosen)
 need(remaining==0,'exact bitset original sum witness');return dict(total=mass,cost=cost,assignment=assign),work,False,min_total

def typed_map(tree,base,target,source_scope,channels,chosen_branches,assignment,scale,tol,src,original_full,remaining,mode):
 need(all(isinstance(source_scope.get(k),str) and len(source_scope[k])==64 and all(v in '0123456789abcdef' for v in source_scope[k]) for k in ('owner_sha','root_sha','source_pin','h_sha','old_plan_sha','original_stock_probe_sha','actual_base_sha','old_target_sha','original_ledger_seal')) and type(source_scope.get('tick')) is int and source_scope['tick']>=1 and type(source_scope.get('zone')) is int and 0<=source_scope['zone']<4 and source_scope['zone'] in source_scope['actual_current_route'] and source_scope['current_safe'][source_scope['zone']] is True,'explicit actual owner/root/source/current scope pins and observed safe zone')
 need(source_scope['actual_base_sha']==pack(np.asarray(base))['sha'] and source_scope['old_target_sha']==pack(np.asarray(target))['sha'],'actual same-root pre-application base and original nominal target pins')
 entries=positive_entries(tree);need(mode in ('same_physical_branch','permute_same_branch_set') and len(chosen_branches)==len(channels)==len(assignment) and len(set(chosen_branches))==len(channels),'explicit unique original branch set permutation or same original assignments');old_br=tuple(c['branch'] for c in channels);need(set(chosen_branches)==set(old_br) and (mode!='same_physical_branch' or chosen_branches==old_br),'no new native branch or changed factual support in same-branch mode');q0=np.asarray(target,dtype='f4');a=np.asarray(base,dtype='f4').reshape(q0.shape);vec=np.zeros(q0.size,'f4');facts=[];mass=0;old_total=sum(c['old_units'] for c in channels);errs=[];shifts=[]
 for i,u,e,gain in sorted(assignment):
  c=channels[i];b=chosen_branches[i];need(any(e==ee and gain==gg for ee,gg in entries[b]),'actual authorized positive electrode of existing masked branch');need(vec[e]==0 and 1<=u<=MAX_U,'unique exact positive Q22 current coordinate');q=np.float32(u)/np.float32(Q);need(f(q)*Q==u,'exact represented Q22 nominal');fact=scale*f(c['value']);err=abs(f(q)*gain-fact);shift=abs(f(q)*gain-F(c['old_units'],Q)*f(c['gain']));need(err<=min(tol,src) and shift<=tol,'literal nominal branch/source tolerance with actual new gain');vec[e]=q;mass+=u;errs.append(float(err/scale));shifts.append(float(shift));facts.append(dict(fact=list(c['fact']),original_branch=c['branch'],original_electrode=c['electrode'],new_branch=b,new_electrode=e,new_gain_exact=pair(gain),u=u))
 need(np.count_nonzero(vec)==len(channels) and np.array_equal((a.ravel()+vec)-a.ravel(),vec),'actual observed same-current base exact FP32 addition, no missing whole-facet coordinate');new_full=original_full-old_total+mass;need(new_full<=remaining,'actual original global remaining branch budget cap, no increase budget');vv=vec.reshape(q0.shape);rv,proof=allocate(a,vv,radius=16);need(proof['status']=='exact' and proof['changed']==0 and np.array_equal(rv,vv),'unchanged Y440 radius16 on explicit new nominal, no radius relaxation')
 # This typed map is purposely NOT SparseCodec or its authority; strongest
 # physical mapping verifier cannot silently accept an alternate electrode.
 return stamp(dict(kind='explicit_new_typed_current_positive_afferent_map_only',mode=mode,scope=source_scope,tree_sha=BranchCodec.pin(tree),actual_base_sha=pack(a)['sha'],old_target_sha=pack(q0)['sha'],entries=facts,new_target=pack(vv),old_current_units=old_total,new_current_units=mass,old_full_pending_units=original_full,new_full_pending_units=new_full,remaining_global_units=remaining,nominal_source_error_max=max(errs),old_branch_shift_max=max(shifts),old_plan_unchanged=True,old_radius16_unchanged=True,existing_SparseCodec_authority=False,actual_source_branch_event_and_commit_required=True,physical_authority=False))

def solve(tree,base,target,channels,src_scope,scale,branch_tol,full_pending,remaining_global,mode,*,source_tol=1e-4,allow_global_slack_diagnostic=False):
 """Same-branch first, then explicit bounded branch assignment permutation.
 Strict mode seeks identical old sum then nonincrease whole pending nominal.
 Optional separate diagnostic may consume existing global slack (never new
 budget); never conflate with strict nonincrease nominal result.
 """
 need(mode in ('same_physical_branch','permute_same_branch_set') and len(channels)==MAX_BRANCHES and len(set(c['branch'] for c in channels))==len(channels) and len({tuple(c['fact']) for c in channels})==len(channels),'bounded exact four literal current facts on distinct original branches');a=np.asarray(base);q0=np.asarray(target);need(a.dtype==q0.dtype==np.float32 and a.size==q0.size and np.isfinite(a).all() and np.isfinite(q0).all() and np.all(q0>=0),'actual finite FP32 current native base and original nominal target');q=q0.ravel();av=a.ravel();orig=q0.tobytes();entries=positive_entries(tree);old_br=tuple(c['branch'] for c in channels);old_total=0;need(set(c['electrode'] for c in channels)==set(map(int,np.flatnonzero(q>0))),'exact original positive current support')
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
