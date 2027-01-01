"""Actual-prefix authority for arbitrary finite native token sequences.
Never create a later decoder row after a wrong, absent or eventless prefix.
Corrective teacher rows are not earned content/EOS. FIT-only caller must
independently verify real native score/readback provenance.
"""
from fractions import Fraction as F
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
EOS=50256
def qualified(rows,wanted,*,eos=EOS,old=False):
 if not wanted or any(type(t) is not int or t<0 or t>=50257 or t==eos for t in wanted):raise ValueError('exact content token sequence excluding EOS')
 if any(r['position']!=i for i,r in enumerate(rows)):raise ValueError('actual sequential positions required')
 out=[];prefix=[];reason='exhausted_actual_rows';completed=False
 for i,r in enumerate(rows):
  if i>len(wanted):raise ValueError('actual row after intended terminal')
  if not (r['event'] and r['native_eventful']):reason='eventless_prefix_or_terminal';break
  if type(r['selected']) is not int or type(r['winner']) is not int or r['selected']!=r['winner']:raise ValueError('actual eventful decision mismatch')
  if not isinstance(r['scores_sha'],str) or len(r['scores_sha'])!=64:raise ValueError('actual full-vocabulary score pin')
  x=unpack(r['x']);assert np.isfinite(x).all()
  target=wanted[i] if i<len(wanted) else eos; earned=r['selected']==target
  out.append(dict(id=r['id'],position=i,x=r['x'],target=target,actual_selected=r['selected'],actual_prefix=tuple(prefix),scores_sha=r['scores_sha'],eventful=True,earned=earned,corrective=not earned,earned_eos=bool(i==len(wanted) and earned),corrective_eos=bool(i==len(wanted) and not earned)))
  if not earned:reason='actual_intended_prefix_next_teacher';break
  if i==len(wanted):reason='earned_actual_natural_eos';completed=True;break
  prefix.append(target)
 if old and not completed:raise ValueError('old factual protection requires complete earned native sequence')
 return dict(status=reason,completed=completed,observations=out,observed_prefix=len(prefix),physical_authority=False)
def conflict_bound(W,X,y,margin):
 """Necessary Frobenius update norm for all differing-label row pairs.
 Exact identical decoder rows with different labels impossible at any
 positive margin. Floating nonzero pair bound is diagnostic lower bound
 (not an exact certified denial near numerical boundaries).
 """
 W=np.asarray(W,dtype='f8');X=np.asarray(X,dtype='f8');y=tuple(y)
 if W.ndim!=2 or X.ndim!=2 or X.shape[1]!=W.shape[0] or len(y)!=len(X) or not np.isfinite(W).all() or not np.isfinite(X).all() or not math.isfinite(margin) or margin<=0:raise ValueError('valid rows and positive margin')
 best=0.;which=None;exact=[]
 for i in range(len(X)):
  for j in range(i):
   a,b=y[i],y[j]
   if a==b:continue
   d=X[i]-X[j]
   # numeric equality includes signed zeros, equal linear decoder inputs.
   if not np.any(d):exact.append((j,i));continue
   deficit=2*margin-float(d@(W[:,a]-W[:,b]));bound=max(0.,deficit)/(math.sqrt(2)*float(np.linalg.norm(d)))
   if bound>best:best=bound;which=(j,i)
 return dict(exact_conflicts=exact,pair_diagnostic_lower=best,limiting_pair=which,physical_authority=False)
