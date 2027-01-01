"""Conservative after-only exact subset residual+margin impossibility; no preference authority."""
from fractions import Fraction
from itertools import combinations
import math,time
import numpy as np
from cover35 import N,from_pair,requirements,structural,clean_actions
from model32 import predict,encode_field,feature
from pair34 import pair_threshold
from bound37 import numerical_envelope,known_sse,lower
from experiments.knowledge_core_unification.hkb.contract import require
VERSION='hkb.after-only-optimistic-margin.v1'
HULL_EPS=Fraction(1,10_000_000_000) # >= parsed simplex tolerance + transform float rounding
VERTICES=tuple(tuple(Fraction.from_float(float(z)) for z in feature(l,p)) for l in (0,63) for p in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)))

def max_affine_rival_minus_candidate(pt,pu):
 """Exact rational affine maximum over vertices plus conservative hull expansion."""
 t=tuple(Fraction.from_float(float(x)) for x in pt);u=tuple(Fraction.from_float(float(x)) for x in pu);require(len(t)==len(u)==3,'typed known predicted feature');delta=tuple(b-a for a,b in zip(t,u));constant=sum((b*b-a*a for a,b in zip(t,u)),Fraction(0));v=max(constant-2*sum((z*d for z,d in zip(y,delta)),Fraction(0)) for y in VERTICES);slack=2*sum((abs(d) for d in delta),Fraction(0))*HULL_EPS;return v+slack

def upper(q,n,eps):
 v=math.nextafter(float(q/(3*n)),math.inf);return math.nextafter(v+4*eps,math.inf)

def margin_certify(cal,pair,types,keys,available):
 begin=time.perf_counter_ns();require(type(types)is tuple and type(keys)is tuple and len(types)==len(keys) and len(set(keys))==len(keys),'complete actual candidate roster');m=from_pair(pair);a=clean_actions(m,available);base=dict(version=VERSION,observed=(m.before,m.after),available=a,types=types,keys=keys,source_authority=False,execution_permitted=False)
 def refused(status):return base|dict(status=status,all_impossible=False,subset_count=0,feasible_subsets=0,comparisons=(),selection_ns=time.perf_counter_ns()-begin)
 if any(s==0 for s,j in a):return refused('unsupported_remaining_before_unlock')
 if len(set(types))!=len(types):return refused('unsupported_same_type_roster')
 models=cal.cap.policy['models']['sparse']
 try:
  req=requirements(models,types);cap,eps=numerical_envelope(models,types);pred={t:predict(models[t],pair.before) for t in types};y=encode_field(pair.after);observed_y=np.isfinite(y).all(axis=1);pair_cache={};rows=[];feasible=0;all_bad=True
  for t,u,deps in req:
   current=tuple(j for j,d in enumerate(deps) if m.after&(1<<j) and m.before&d==d);actual=tuple(j for j in range(N) if observed_y[j] and np.isfinite(pred[t][j]).all() and np.isfinite(pred[u][j]).all());require(current==actual,'actual current predicted pair support differs from dependencies');known={t:known_sse(pred[t],y,current),u:known_sse(pred[u],y,current)};possible_new=tuple(j for side,j in a if m.before&deps[j]==deps[j]);future={}
   for own,other in ((t,u),(u,t)):
    future[(own,other)]={j:max_affine_rival_minus_candidate(pred[own][j],pred[other][j]) for j in possible_new}
   pair_cache[(t,u)]=(current,known,future,pair_threshold(cal,'sparse',t,u))
  for n in range(len(a)+1):
   for subset in combinations(a,n):
    s=structural(m.add(subset),req);rec=dict(subset=subset,structural=s,feasible=s['supported'],ordered=(),impossible=(),all_candidates_impossible=True)
    if not s['supported']:rows.append(rec);continue
    feasible+=1;imp={t:[] for t in types};ordered=[]
    for t,u,common,need,lack in s['pairs']:
     current,known,future,thr=pair_cache[(t,u)];require(set(current)<=set(common),'nonmonotone after-only common support');new=tuple(j for j in common if j not in current);ta,tb,margin=thr
     for own,other,th in ((t,u,ta),(u,t,tb)):
      q=known[other]-known[own]+sum((future[(own,other)][j] for j in new),Fraction(0));lb=lower(known[own],len(common),eps);ub=upper(q,len(common),eps);why=[]
      if th is None or margin is None:why.append('unqualified_ordered_calibration')
      else:
       if lb>th:why.append('optimistic_residual_lower_exceeds_threshold')
       if ub<margin:why.append('optimistic_margin_upper_below_required_gap')
      if why:imp[own].append((other,tuple(why)))
      ordered.append(dict(candidate=own,rival=other,current_common=current,future_common=new,exact_common_denominator=3*len(common),candidate_cost_lower=lb,threshold=th,margin_upper=ub,required_margin=margin,optimistic_margin_sum_numerator=q.numerator,optimistic_margin_sum_denominator=q.denominator,impossible_reason=tuple(why)))
    blocked=all(imp[t] for t in types);all_bad &= blocked;rec|=dict(ordered=tuple(ordered),impossible=tuple((t,tuple(imp[t])) for t in types),all_candidates_impossible=blocked);rows.append(rec)
  status='all_candidates_impossible_every_after_subset' if all_bad else 'no_global_after_margin_certificate';return base|dict(status=status,all_impossible=all_bad,subset_count=len(rows),feasible_subsets=feasible,comparisons=tuple(rows),roundoff_eps=eps,hull_eps=float(HULL_EPS),global_sse_cap=cap,selection_ns=time.perf_counter_ns()-begin)
 except (ValueError,TypeError,KeyError,IndexError,OverflowError,FloatingPointError):return refused('unsupported_numeric_after_margin_bound')
