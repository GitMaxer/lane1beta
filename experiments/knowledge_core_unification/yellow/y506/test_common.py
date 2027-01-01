from fractions import Fraction as F
import itertools
import numpy as np
import pytest
from experiments.knowledge_core_unification.yellow.y505.lattice import exact
from experiments.knowledge_core_unification.yellow.y506.common import common

def actual(x,y):return sum((exact(v)-exact(p) for p,v in zip(x,y)),F(0))

def oracle(x,q,radius):
 vals=[]
 for p,t in zip(x,q):
  if t==0:vals.append([p]);continue
  c=np.float32(p+t);lo=hi=c;candidates=[c]
  for _ in range(radius):
   lo=np.nextafter(lo,np.float32(-np.inf));hi=np.nextafter(hi,np.float32(np.inf));candidates += [lo,hi]
  vals.append([v for v in candidates if exact(v)>exact(p) and abs(exact(v)-exact(p)-exact(t))<=exact(2e-7)])
 d={}
 for row in itertools.product(*vals):
  e=actual(x,row)-sum(map(exact,q),F(0));cost=sum((exact(v)-exact(p)-exact(t))**2 for p,v,t in zip(x,row,q))
  if e not in d or cost<d[e]:d[e]=cost
 return d

def test_exhaustive_common_exact_oracle():
 rng=np.random.default_rng(12806)
 for _ in range(60):
  x=rng.uniform(-.05,.08,4).astype('f4');a=rng.uniform(.01,.08,4).astype('f4');a[2]=0;b=a.copy();b[[0,1,3]]=b[[3,1,0]]
  y,z,rec=common(x,a,b,radius=2);A=oracle(x,a,2);B=oracle(x,b,2);E=[e for e in A.keys()&B.keys() if abs(e)<=exact(1e-7)]
  assert (rec['status']=='exact_common')==bool(E)
  assert actual(x,y)==actual(x,z) and actual(x,y)==F(*rec['actual'])
  assert y[2]==z[2]==x[2]
  if E:
   e=min(E,key=lambda e:(abs(e),A[e]+B[e],e))
   assert e==F(*rec['nominal_error'])
   cost=sum((exact(v)-exact(p)-exact(t))**2 for p,v,t in zip(x,y,a))+sum((exact(v)-exact(p)-exact(t))**2 for p,v,t in zip(x,z,b))
   assert cost==A[e]+B[e]
  else:assert np.array_equal(x,y) and np.array_equal(x,z)

def test_fail_closed():
 x=np.array([1e20,0],dtype='f4');a=np.array([.01,0],dtype='f4')
 y,z,r=common(x,a,a);assert r['status']=='no_common_attainable' and np.array_equal(x,y) and np.array_equal(x,z)
 with pytest.raises(ValueError):common(x,a,a[::-1])
 with pytest.raises(ValueError):common(x,a,a,total_limit=1e-3)

def test_determinism_same_current_base_only():
 x=np.array([.02600135,.01357761,.0018476,-.0141457,.0251783,-.00569506,-.00439409],dtype='f4');a=np.array([.13145852,.02546453,.05384541,.12724781,.01726151,.0393858,.03733516],dtype='f4')
 y,z,r=common(x,a,a[::-1]);Y,Z,R=common(x.copy(),a.copy(),a[::-1].copy());assert r==R and np.array_equal(y,Y) and np.array_equal(z,Z) and (r['status']!='exact_common' or actual(x,y)==actual(x,z))

def test_archived_scope():
 import json
 from pathlib import Path
 d=json.loads(Path(__file__).with_name('actual.json').read_text());s=d['summary'];assert s['attempts']==110 and s['feasible']==106 and s['rescue_old_numeric_refusal']==4 and s['failed_old_fp32']==4 and s['same_current_base']==55 and s['same_base_both_feasible']==53 and s['same_base_contrasting']==44
 assert s['max_nominal_error']<=1e-7 and s['max_coordinate_error']<=2e-7
