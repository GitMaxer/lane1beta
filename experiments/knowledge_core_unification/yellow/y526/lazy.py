"""Exact lexicographic branch-and-bound for native action previews.
For a *fully qualified* fixed subset under exact nominal branch dose, its
objective is (-cardinality, nominal branch mass, actual nonnegative tonic,
subset). Lower bound uses tonic=0 only, known before preview. Skips only
dominated candidates, not based on unknown native labels.
"""
from fractions import Fraction as F
def rational(x):
 if not isinstance(x,(tuple,list)) or len(x)!=2 or any(type(i) is not int for i in x) or x[1]<=0:raise ValueError('exact rational branch cost')
 return F(*x)
def key(subset,mass,tonic):
 if tuple(sorted(set(subset)))!=subset or len(subset) not in (1,2) or any(type(i) is not int or i not in (0,1) for i in subset) or type(tonic) is not int or tonic<0 or mass<=0:raise ValueError('fixed candidate and exact nonnegative cost')
 return (-len(subset),mass,tonic,subset)
def lazy_select(specs,preview):
 specs=list(specs)
 if len({s['subset'] for s in specs})!=len(specs):raise ValueError('unique pre-known subsets')
 planned=[]
 for s in specs:
  sub=s['subset'];m=rational(s['mass']);planned.append((key(sub,m,0),s))
 planned.sort(key=lambda t:t[0]);best=None;bestkey=None;tested=[];skipped=[]
 for lb,spec in planned:
  if bestkey is not None and lb>=bestkey:
   skipped.append(dict(subset=spec['subset'],reason='dominated_by_qualified_lexicographic_lower_bound',lower=[lb[0],(lb[1].numerator,lb[1].denominator),lb[2],lb[3]],winner=best['subset']));continue
  r=preview(spec)
  if tuple(r['subset'])!=spec['subset'] or r['status'] not in ('qualified','refused'):raise ValueError('actual speculative verdict for selected candidate')
  tested.append(spec['subset'])
  if r['status']=='qualified':
   m=rational(r['cost_branch'])
   if m!=lb[1]:raise ValueError('exact nominal branch mass required for qualified candidate')
   k=key(spec['subset'],m,r['cost_tonic'])
   if bestkey is None or k<bestkey:best=r;bestkey=k
 return best,dict(tested=tested,skipped=skipped)
