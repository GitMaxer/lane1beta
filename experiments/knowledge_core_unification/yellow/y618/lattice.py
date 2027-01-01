"""Exact Q22 nominal alternative at one actually observed FP32 base.
Original target not mutated and original Y440 radius16 unchanged. Nominal
candidate only; actual source/branch/native event/commit still mandatory.
"""
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
Q=2**22;MAX_U=2**24;MAX_OPTIONS=16384;MAX_TRANSITIONS=1000000;MAX_STATES=100000

def need(c,m):
 if not c:raise ValueError(m)
def stamp(v):return dict(v,sha=digest(v))
def pair(x):return [x.numerator,x.denominator]
def f(x):return F(float(x))
def ceil(x):return -((-x.numerator)//x.denominator)
def floor(x):return x.numerator//x.denominator
def power2(k):return F(2**k) if k>=0 else F(1,2**(-k))
def binade(x):
 need(x>0,'positive exact normal binade');e=x.numerator.bit_length()-x.denominator.bit_length()
 if x<power2(e):e-=1
 if x>=power2(e+1):e+=1
 return e

def interval(old_units,gain,fact_amplitude,branch_tol,source_tol_scaled,*,generous=False):
 """Integer candidate interval. Generous is only an impossibility superset
 around old branch nominal; admissible additionally preserves literal source
 nominal within existing branch and scaled source tolerances. Actual measured
 source still separately required; no worst-case future model assertion.
 """
 need(type(old_units) is int and 1<=old_units<=MAX_U and gain>0 and branch_tol>0 and source_tol_scaled>0 and fact_amplitude>0,'exact positive original nominal and factual scope')
 old=F(old_units,Q)*gain;lo=old-branch_tol;hi=old+branch_tol
 if not generous:
  tol=min(branch_tol,source_tol_scaled);lo=max(lo,fact_amplitude-tol);hi=min(hi,fact_amplitude+tol)
 return max(1,ceil(lo*Q/gain)),min(MAX_U,floor(hi*Q/gain))

def parity_certificate(base,lo,hi):
 """Exact dyadic obstruction: odd fine-binade base, even Q22 q',
 one-binade coarser sum, subtraction result q'±one fine ULP representable.
 Certificate covers all candidate integer values within interval.
 """
 b=f(base)
 if b<=0 or lo>hi:return None
 q0,q1=F(lo,Q),F(hi,Q);e=binade(q0);fine=power2(e-23);be=binade(b);sum_e=binade(b+q0);ratio=F(1,Q)/fine;bm=b/fine
 if not (-126<=e<=126 and be==e and binade(q1)==e and sum_e==e+1==binade(b+q1) and ratio.denominator==1 and ratio.numerator%2==0 and bm.denominator==1 and bm.numerator%2==1 and q0-fine>=power2(e) and q1+fine<power2(e+1)):return None
 return dict(kind='odd_fine_base_even_Q22_sum_coarser_parity_obstruction',base_exact=pair(b),base_fine_units=bm.numerator,q22_step_fine_units=ratio.numerator,fine_spacing=pair(fine),sum_spacing=pair(2*fine),q_binade_exponent=e,sum_binade_exponent=sum_e,lower_units=lo,upper_units=hi,all_integer_candidates_refused=True,proof='exact b+q is odd in fine units, adjacent coarser float32 rounds ±one fine unit; subtraction q±fine exactly representable and unequal to q')

def options(base,lo,hi,*,max_options=MAX_OPTIONS):
 need(type(max_options) is int and 1<=max_options<=MAX_OPTIONS,'bounded integer enumeration');n=max(0,hi-lo+1)
 if n>max_options:return None,dict(status='bounded_unknown',candidate_count=n,exact_count=None)
 if n==0:return [],dict(status='complete_empty_interval',candidate_count=0,exact_count=0)
 u=np.arange(lo,hi+1,dtype='i8');q=u.astype('f4')/np.float32(Q);need(np.all(q.astype('f8')*Q==u),'exact represented Q22 nominal');b=np.float32(base);d=(np.float32(b+q)-b).astype('f4');good=u[(d==q)&np.isfinite(d)];par=parity_certificate(b,lo,hi)
 if par is not None:need(len(good)==0,'parity certificate independently enumerated exact')
 return list(map(int,good)),dict(status='complete_exact_integer_enumeration',candidate_count=n,exact_count=len(good),exact_units_sha=digest(good.tolist()),parity_certificate=par)

def optimize(option_lists,costs,orig_total,*,transition_cap=MAX_TRANSITIONS,state_cap=MAX_STATES):
 """Exact bounded same-total first, then maximum nonincreasing total,
 exact squared literal amplitude error + deterministic units as tie break.
 No approximate nearest result from incomplete DP.
 """
 need(len(option_lists)==len(costs)>0 and type(orig_total) is int and orig_total>0 and type(transition_cap) is int and 1<=transition_cap<=MAX_TRANSITIONS and type(state_cap) is int and 1<=state_cap<=MAX_STATES,'exact bounded lattice optimization')
 if any(not a for a in option_lists):return dict(status='proved_impossible_empty_channel',same_total_feasible=False,nonincrease_feasible=False,work=0,units=None)
 dp={0:(F(0),())};work=0
 for opts,co in zip(option_lists,costs,strict=True):
  nxt={};need(set(opts)==set(co),'exact per-channel objective coverage')
  for total,(cost,prefix) in dp.items():
   for u in opts:
    work+=1
    if work>transition_cap:return dict(status='bounded_unknown',same_total_feasible=None,nonincrease_feasible=None,work=work,units=None)
    t=total+u
    if t>orig_total:continue
    cand=(cost+co[u],prefix+(u,));old=nxt.get(t)
    if old is None or cand<old:nxt[t]=cand
    if len(nxt)>state_cap:return dict(status='bounded_unknown',same_total_feasible=None,nonincrease_feasible=None,work=work,units=None)
  dp=nxt
  if not dp:break
 if not dp:return dict(status='proved_impossible_total_nonincrease',same_total_feasible=False,nonincrease_feasible=False,work=work,units=None)
 t=orig_total if orig_total in dp else max(dp);cost,units=dp[t];return dict(status='exact_identical_total_candidate' if t==orig_total else 'exact_nonincreasing_total_candidate',same_total_feasible=t==orig_total,nonincrease_feasible=True,units=list(units),total_units=t,objective_squared_literal_error=pair(cost),work=work,terminal_states=len(dp))

def solve(base,target,channels,scale,branch_tol,full_pending_units,remaining_global_units,*,source_tol=1e-4,max_options=MAX_OPTIONS,transition_cap=MAX_TRANSITIONS,state_cap=MAX_STATES):
 """One actually observed current base. `channels` maps literal fact to
 immutable actual electrode/gain and factual h value; no old data mutation.
 Separate exact nominal offer only when all channels and original global
 dose constraints hold. Existing Y440 radius16 remains untouched.
 """
 a=np.asarray(base);q0=np.asarray(target);need(a.dtype==q0.dtype==np.float32 and a.size==q0.size and np.isfinite(a).all() and np.isfinite(q0).all() and np.all(q0>=0),'finite actual FP32 base and existing nominal target');a=a.reshape(q0.shape);av=a.ravel();q=q0.ravel();orig_bytes=q.tobytes();base_sha=pack(a)['sha'];target_sha=pack(q0)['sha'];sc=f(scale);tol=f(branch_tol);src=f(source_tol)*sc
 need(sc>0 and 0<tol<=F(str(1e-4)) and src>0 and type(full_pending_units) is type(remaining_global_units) is int and 0<full_pending_units<=remaining_global_units,'exact original global nominal/budget tolerance and scaled source')
 es=[c['electrode'] for c in channels];need(len(es)==len(set(es))==len(np.flatnonzero(q>0)) and set(es)==set(map(int,np.flatnonzero(q>0))) and len({tuple(c['fact']) for c in channels})==len(channels),'exact positive support one unique original fact/electrode')
 rows=[];option_lists=[];costs=[];unknown=False;old_total=0;generous_proved_impossible=False
 for c in channels:
  e=c['electrode'];g=f(c['gain']);fact=f(c['value'])*sc;u=f(q[e])*Q;need(u.denominator==1 and 1<=u<=MAX_U,'existing represented original Q22 target');u=int(u);old_total+=u
  lo,hi=interval(u,g,fact,tol,src);gl,gh=interval(u,g,fact,tol,src,generous=True);need(gl<=lo and hi<=gh,'admissible factual interval subset of generous unchanged branch tolerance')
  oo,info=options(av[e],lo,hi,max_options=max_options);gg,ginfo=options(av[e],gl,gh,max_options=max_options);unknown|=oo is None;generous_proved_impossible|=gg is not None and not gg
  if oo is not None:option_lists.append(oo);costs.append({v:(F(v,Q)*g-fact)**2 for v in oo})
  rows.append(dict(fact=list(c['fact']),electrode=e,branch=c['branch'],old_units=u,gain_exact=pair(g),scaled_fact_exact=pair(fact),admissible_interval=[lo,hi],admissible=info,generous_interval=[gl,gh],generous=ginfo,physical_authority=False))
 need(old_total<=full_pending_units and q.tobytes()==orig_bytes and pack(a)['sha']==base_sha,'immutable actual base/old nominal and original budget')
 if unknown:
  # A fully exhausted channel proves impossibility even if another channel
  # bounded unknown; otherwise no approximate candidate.
  empty=any(r['admissible']['exact_count']==0 for r in rows);result=dict(status='proved_impossible_empty_channel' if empty else 'bounded_unknown',same_total_feasible=False if empty else None,nonincrease_feasible=False if empty else None,units=None,work=0)
 else:result=optimize(option_lists,costs,old_total,transition_cap=transition_cap,state_cap=state_cap)
 nominal=None
 if result['units'] is not None:
  v=np.zeros_like(q);errors=[];shifts=[]
  for c,u in zip(channels,result['units'],strict=True):
   e=c['electrode'];g=f(c['gain']);fact=f(c['value'])*sc;v[e]=np.float32(u)/np.float32(Q);err=abs(f(v[e])*g-fact);shift=abs((f(v[e])-f(q[e]))*g);need(err<=min(tol,src) and shift<=tol,'explicit literal factual nominal/old branch tolerance');errors.append(float(err/sc));shifts.append(float(shift))
  new_total=result['total_units'];new_full=full_pending_units-old_total+new_total;need(new_total<=old_total and new_full<=full_pending_units<=remaining_global_units and np.array_equal(v>0,q>0) and np.array_equal((av+v)-av,v),'exact same support actual base addition, no increase whole global nominal');new=v.reshape(q0.shape);rv,proof=allocate(a,new,radius=16);need(proof['status']=='exact' and proof['changed']==0 and np.array_equal(rv,new),'existing unchanged Y440 radius16 already exact for separate nominal candidate')
  nominal=dict(kind='separately_explicit_nominal_quantization_candidate_only',target=pack(new),exact_base_sha=base_sha,old_target_sha=target_sha,new_current_units=new_total,new_full_pending_units=new_full,max_nominal_source_error=max(errors),max_old_branch_shift=max(shifts),old_radius16_unchanged=True,actual_measured_source_error_guard_required=True,physical_authority=False)
 out=dict(status=result['status'],old_target_sha=target_sha,actual_base_sha=base_sha,old_current_units=old_total,old_full_pending_units=full_pending_units,remaining_global_units=remaining_global_units,scale_exact=pair(sc),existing_branch_tol=pair(tol),scaled_source_nominal_tol=pair(src),rows=rows,optimization=result,generous_superset_proved_impossible=generous_proved_impossible,nominal_candidate=nominal,old_plan_unchanged=True,old_radius16_unchanged=True,physical_authority=False)
 return stamp(out)
