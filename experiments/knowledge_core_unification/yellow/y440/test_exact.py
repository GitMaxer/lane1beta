from fractions import Fraction
from itertools import product
import numpy as np
from .exact import allocate

def test_small_exhaustive():
 rng=np.random.default_rng(42)
 for _ in range(50):
  x=rng.uniform(-.05,.05,3).astype('f4');q=(rng.integers(1,2**19,3).astype('f4')/2**22).astype('f4');opt=[]
  for v in q:
   one=np.nextafter(v,np.float32(0));two=np.nextafter(v,np.float32(np.inf));opt.append((one,v,two))
  best=None
  for vals in product(*opt):
   d=np.asarray(vals,'f4');off=[Fraction(float(a))-Fraction(float(b)) for a,b in zip(d,q)]
   if sum(off)==0 and np.array_equal((x+d)-x,d):
    score=sum(v*v for v in off);best=score if best is None else min(best,score)
  d,a=allocate(x,q,radius=1)
  assert (a['status']=='exact')==(best is not None)
  if best is not None:assert sum((Fraction(float(u))-Fraction(float(v)))**2 for u,v in zip(d,q))==best

def test_impossible_and_zero():
 x=np.array([.008319106884300709],dtype='f4');q=np.array([.058476924896240234],dtype='f4');d,r=allocate(x,q);assert r['status']=='unmatched' and np.array_equal(d,q)
 assert allocate(x,q*0)[1]['status']=='exact'
