import random
from fractions import Fraction as F
import pytest
from experiments.knowledge_core_unification.yellow.y546.facets import pack,groups,split_count,contiguous

def brute(p,g):
 a=groups(p);G=tuple(sorted((F(float(x)) for x in g),reverse=True));K=len(G);best=None
 def rec(i,b):
  nonlocal best
  if i==len(a):
   c=(len(b),sum((sum((1/x for x in G[:n]),F(0)) for n in b),F(0)))
   if best is None or c<best:best=c
   return
  n=len(a[i])
  for j,x in enumerate(b):
   if x+n<=K:rec(i+1,b[:j]+[x+n]+b[j+1:])
  rec(i+1,b+[n])
 rec(0,[]);return best

def test_whole_facet_removes_split():
 p=list(range(8));r=pack(p,[1,.9,.8,.7,.6,.5,.4]);b=contiguous(p,[1,.9,.8,.7,.6,.5,.4])
 assert r['count']==b['count']==2 and split_count(r['bins'])==0 and b['splits']==1 and r['bound']<b['bound']
def test_random_exact():
 rng=random.Random(274021)
 for _ in range(1000):
  p=[4*i+j for i in range(rng.randint(1,7)) for j in range(rng.randint(1,4))];g=[rng.randint(1,100)/100 for _ in range(rng.randint(4,8))]
  r=pack(p,g);assert (r['count'],r['bound'])==brute(p,g) and split_count(r['bins'])==0
def test_refuse():
 with pytest.raises(ValueError):pack([0,1,2,3],[1,.9,.8])
 with pytest.raises(ValueError):pack([0,0],[1,.9,.8])
