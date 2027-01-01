from fractions import Fraction as F
import itertools
import numpy as np
import pytest
from .lattice import allocate, exact

def test_actual_dose_not_rounded_subtraction():
 x=np.array([.03,-.01,0],dtype='f4');q=np.array([.04,.02,0],dtype='f4');y,r=allocate(x,q)
 d=[exact(b)-exact(a) for a,b in zip(x,y)]
 assert sum(d,F(0))==F(*r['actual_total'])
 assert y[2]==x[2]
 if r['status']=='exact':assert sum(d,F(0))==sum(map(exact,q),F(0))
 else:assert np.array_equal(y,x)

def test_exhaustive_independent_oracle():
 rng=np.random.default_rng(12805)
 for _ in range(60):
  a=rng.uniform(-.05,.08,3).astype('f4');q=rng.uniform(.01,.08,3).astype('f4')
  y,r=allocate(a,q,radius=2);vs=[]
  for x,t in zip(a,q):
   c=np.float32(x+t);hi=lo=c;opts=[c]
   for i in range(2):lo=np.nextafter(lo,np.float32(-np.inf));hi=np.nextafter(hi,np.float32(np.inf));opts.extend((lo,hi))
   vs.append([v for v in opts if exact(v)>exact(x) and abs(exact(v)-exact(x)-exact(t))<=exact(2e-7)])
  valid=[(sum((exact(v)-exact(x)-exact(t))**2 for v,x,t in zip(row,a,q)),row) for row in itertools.product(*vs) if sum((exact(v)-exact(x) for v,x in zip(row,a)),F(0))==sum(map(exact,q),F(0))]
  assert (r['status']=='exact')==bool(valid)
  if valid:assert sum((exact(v)-exact(x)-exact(t))**2 for v,x,t in zip(y,a,q))==min(c for c,_ in valid)
  else:assert np.array_equal(y,a)

def test_nonnegative_and_refusal():
 x=np.array([1e20,0],dtype='f4');q=np.array([.01,0],dtype='f4');y,r=allocate(x,q);assert r['status']=='exact_total_refusal' and np.array_equal(x,y)
 with pytest.raises(ValueError):allocate(x,np.array([-.01,0],dtype='f4'))
