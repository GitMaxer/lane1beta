from fractions import Fraction as F
import itertools,random
import pytest
from experiments.knowledge_core_unification.yellow.y509.budget import certify,verify,pair

def test_exact_threshold_and_terminal():
 masses=[[(1,4),(1,4)],[(1,4)]]
 a=certify(masses,[0,0],(1,4),(1,1));assert a['status']=='not_proven_impossible' and verify(a)
 b=certify(masses,[0,0],(1,3),(1,1));assert b['status']=='terminal_budget_refusal' and F(*b['deficit'])==F(1,12)
 c=certify(masses,[1,0],(1,2),(1,1));assert c['status']=='not_proven_impossible'
 with pytest.raises(ValueError):certify(masses,[0,0],(0,1),(1,1),mode='stock_shadow')

def test_independent_exhaustive_small():
 rng=random.Random(12509)
 for _ in range(100):
  z=[[F(rng.randrange(1,8),16) for i in range(rng.randrange(1,5))] for j in range(2)];c=[rng.randrange(len(j)+1) for j in z];spent=F(rng.randrange(8),16);budget=spent+F(rng.randrange(16),16)
  r=certify([[pair(v) for v in j] for j in z],c,pair(spent),pair(budget));remaining=[v for j,i in zip(z,c) for v in j[i:]];perms=list(itertools.permutations(remaining));possible=any(spent+sum(v,F(0))<=budget for v in perms)
  assert (r['status']!='terminal_budget_refusal')==possible

def test_real_tolerance_safe():
 m=[[(1,4)],[(1,4)]];r=certify(m,[0,0],(0,1),pair(F(1,2)-F(1,10_000_000)),tolerance=(1,10_000_000));assert r['status']=='not_proven_impossible'
 r=certify(m,[0,0],(0,1),pair(F(1,2)-F(3,10_000_000)),tolerance=(1,10_000_000));assert r['status']=='terminal_budget_refusal'

def test_archived_scope():
 import json
 from pathlib import Path
 d=json.loads(Path(__file__).with_name('actual.json').read_text());s=d['summary'];assert s['Y503']['arms']==36 and s['Y503']['certified_impossible']==24 and s['Y503']['hypothetical_avoidable']==1344 and s['Y503']['actual_physical_ticks']==1632
 assert s['Y500']['certified_impossible']==s['Y507']['certified_impossible']==0
