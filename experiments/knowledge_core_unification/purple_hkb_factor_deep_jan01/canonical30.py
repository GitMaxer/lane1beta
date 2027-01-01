"""Stable exact complete-product score encoding, fixed binary64 policy.
The uniform-magnitude case uses exact integer dot products of bipolar anchors.
For general finite weights, near a decimal rounding boundary recompute the
signed sum with math.fsum in a fixed order in BOTH independent solvers.
"""
import math
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import require
from deep30 import MAX_PRODUCTS

def scores_canonical(p,full_matrix=None):
 require(p.total()<=MAX_PRODUCTS,'factor path Cartesian budget');a=p.a
 no=len(a.O);npair=len(a.A);nx=len(p.ix)
 if nx==0:dot=np.zeros((npair,no),float);exact_uniform=True
 else:
  weights=np.abs(p.y);unit=weights[0];exact_uniform=bool(np.all(weights==unit))
  if exact_uniform:
   sign=np.sign(p.y).astype(np.int32)
   if full_matrix is None:dot=(a.A[:,p.ix].astype(np.int32)*sign)@a.O[:,p.ix].astype(np.int32).T
   else:dot=(full_matrix[:,p.ix].astype(np.int32)@sign).reshape(npair,no)
   dot=dot.astype(float)*unit
  elif full_matrix is None:dot=(a.A[:,p.ix]*p.y)@a.O[:,p.ix].T
  else:dot=(full_matrix[:,p.ix]@p.y).reshape(npair,no)
 # Same association and round order for both independent score layouts.
 s=dot+p.pair_side[:,None]+p.obj_side[None,:]
 if not exact_uniform:
  # |dot| <= sum(abs(y)) ~= 1; bipolar products are exact sign changes.
  # Conservative bound for n additions and two side terms, plus decimal scaling.
  eps=np.finfo(float).eps;err=2*(nx+4)*eps*max(1.,float(np.sum(abs(p.y))))+1e-15
  scaled=s*1e12;frac=scaled-np.floor(scaled);border=np.abs(frac-.5)<=err*1e12+.001
  for i,j in zip(*np.nonzero(border)):
   if full_matrix is None:v=a.A[i,p.ix]*a.O[j,p.ix]
   else:v=full_matrix[i*no+j,p.ix]
   exact=math.fsum(float(x)*float(y) for x,y in zip(v,p.y));s[i,j]=exact+p.pair_side[i]+p.obj_side[j]
 s=np.round(s.ravel(),12);require(np.isfinite(s).all(),'nonfinite factor path product scores');return s
