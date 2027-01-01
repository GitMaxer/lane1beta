"""Optimistic residual lower bound; conditional early refusal only, no candidate deletion."""
from fractions import Fraction
import math,time,itertools
import numpy as np
from cover35 import ALL,N,from_pair,requirements,clean_actions
from model32 import predict,encode_field
from pair34 import pair_threshold
from experiments.knowledge_core_unification.hkb.contract import require
VERSION='hkb.optimistic-append-only-residual-bound.v1'

def numerical_envelope(models,types):
 """For bounded input features |x|<=1, conservative finite affine output/SSE cap.
 Actual CPU floating dot uses fixed <=6 coefficients per output (plus bias). Factor
 2 and additive1 safely overbound rounding; 64 ulps of global SSE cap plus1e-10
 exceed double rounding of fsum, division and round12. Unsupported -> no bound.
 """
 vmax=0.
 for t in types:
  m=models[t];require(m['kind']=='sparse' and tuple(p['out'] for p in m['parts'])==tuple(range(N)),'fixed complete sparse operator required')
  for p in m['parts']:
   blocks=p['blocks'];require(type(blocks)is tuple and 1<=len(blocks)<=2 and len(set(blocks))==len(blocks) and all(type(k)is int and 0<=k<N for k in blocks),'fixed typed sparse dependency required');W=np.asarray(p['W'],float);bias=np.asarray(p['bias'],float);require(W.shape==(3*len(blocks),3) and bias.shape==(3,) and np.isfinite(W).all() and np.isfinite(bias).all(),'finite bounded sparse coefficients required')
   for j in range(3):vmax=max(vmax,2*(math.fsum(abs(float(x)) for x in W[:,j])+abs(float(bias[j]))+1.))
 cap=3*N*(vmax+1.)**2;require(math.isfinite(cap) and cap>0,'unbounded numeric residual precision');eps=max(1e-10,64*math.ulp(cap));return cap,eps

def known_sse(p,y,ix):
 # Exactly the existing model32 residual's IEEE float squared terms, rational sum.
 terms=tuple((float(v)-float(z))**2 for v,z in zip(p[list(ix)].ravel(),y[list(ix)].ravel()));require(all(math.isfinite(t) and t>=0 for t in terms),'invalid finite residual term');return sum((Fraction.from_float(t) for t in terms),Fraction(0))

def lower(sse,n,eps):
 if n<=0:return None
 q=sse/(3*n);v=math.nextafter(float(q),-math.inf);return max(0.,math.nextafter(v-eps,-math.inf))

def certify(cal,pair,types,keys,available):
 """No unmeasured values used. Conditional to exact current append-only offer."""
 start=time.perf_counter_ns();require(type(types)is tuple and type(keys)is tuple and len(types)==len(keys) and len(set(keys))==len(keys),'complete actual candidate roster');m=from_pair(pair);a=clean_actions(m,available);base=dict(version=VERSION,observed=(m.before,m.after),available=a,types=types,keys=keys,source_authority=False,execution_permitted=False);models=cal.cap.policy['models']['sparse']
 if len(set(types))!=len(types):return base|dict(status='unsupported_same_type_roster',all_impossible=False,comparisons=(),impossible=(),selection_ns=time.perf_counter_ns()-start)
 try:
  req=requirements(models,types);cap,eps=numerical_envelope(models,types);potential=m.add(a);pred={t:predict(models[t],pair.before) for t in types};y=encode_field(pair.after);observed_y=np.isfinite(y).all(axis=1);require(all(np.isfinite(p).all(axis=1).sum()<=N for p in pred.values()),'fixed predicted support');rows=[];impossible={t:[] for t in types}
  for t,u,deps in req:
   current=tuple(j for j,d in enumerate(deps) if m.after&(1<<j) and m.before&d==d);actual=tuple(j for j in range(N) if observed_y[j] and np.isfinite(pred[t][j]).all() and np.isfinite(pred[u][j]).all());require(current==actual,'actual current known prediction support differs from frozen dependency mask');potential_ix=tuple(j for j,d in enumerate(deps) if potential.after&(1<<j) and potential.before&d==d);require(set(current)<=set(potential_ix),'nonmonotone possible support');max_common=len(potential_ix);ta,tb,margin=pair_threshold(cal,'sparse',t,u)
   row=dict(types=(t,u),known_common=current,maximum_common=potential_ix,max_possible_before=potential.before.bit_count(),max_possible_after=potential.after.bit_count(),margin=margin,ordered=[])
   for own,other,thr in ((t,u,ta),(u,t,tb)):
    sse=known_sse(pred[own],y,current);lb=lower(sse,max_common,eps);why=None
    if thr is None:why='unqualified_ordered_calibration'
    elif potential.before.bit_count()<5 or potential.after.bit_count()<5 or max_common<3:why='insufficient_maximum_possible_support'
    elif lb is not None and lb>thr:why='optimistic_lower_residual_exceeds_threshold'
    if why:impossible[own].append((other,why))
    row['ordered'].append(dict(candidate=own,rival=other,observed_sse_numerator=sse.numerator,observed_sse_denominator=sse.denominator,conservative_lower=lb,threshold=thr,impossible_reason=why))
   rows.append(row)
  all_bad=all(impossible[t] for t in types);return base|dict(status='all_candidates_impossible_under_offered_append_only_completion' if all_bad else 'no_global_impossibility_certificate',all_impossible=all_bad,comparisons=tuple(rows),impossible=tuple((t,tuple(impossible[t])) for t in types),roundoff_eps=eps,global_sse_cap=cap,selection_ns=time.perf_counter_ns()-start)
 except (ValueError,TypeError,KeyError,IndexError,OverflowError,FloatingPointError):return base|dict(status='unsupported_numeric_bound',all_impossible=False,comparisons=(),impossible=(),selection_ns=time.perf_counter_ns()-start)

def retained(before,after,models,types):
 """Fail if source decoded old fields or already-computable predictions changed."""
 for a,b in ((before.before,after.before),(before.after,after.after)):
  old={r[0]:r for r in a.rows};new={r[0]:r for r in b.rows};require(all(new.get(i)==v for i,v in old.items()),'decoded prior actually measured facet changed; bound retired')
 for t in types:
  x,y=predict(models[t],before.before),predict(models[t],after.before);known=np.isfinite(x).all(axis=1);require(np.isfinite(y[known]).all() and np.array_equal(x[known],y[known]),'already computable frozen prediction changed; bound retired')
 return True
