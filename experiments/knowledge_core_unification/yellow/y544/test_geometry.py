import random,pytest
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y544.geometry import frontier

def g(k):return [(i,i,1./(i+1)) for i in range(k)]
def test_independent_capacity():
 r=frontier([g(4),g(7)],[4,7])
 assert r['baseline'].batches==(1,2)
 assert r['latency_first'].batches==(1,1)
 assert r['latency_first'].widths==(4,7)
 assert r['precision_noninferior'].reciprocal<=r['baseline'].reciprocal
def test_same_geometry_not_amplitudes():
 row=[g(8),g(7)]
 assert frontier(row,[16,16])==frontier([list(reversed(z)) for z in row],[16,16])
def test_random_exact_pareto():
 r=random.Random(274011)
 for _ in range(1000):
  a,b=r.randint(3,10),r.randint(3,10);gains=[[(i,i,r.randint(1,99)/100.) for i in range(k)] for k in (a,b)]
  n=[r.randint(1,64),r.randint(1,64)];q=frontier(gains,n)
  x=q['latency_first'];base=q['baseline']
  assert x.key<=base.key and q['precision_noninferior'].reciprocal<=base.reciprocal and q['geometry_budget_10pct'].reciprocal<=F(11,10)*base.reciprocal
  assert any(x.metrics==u.metrics for u in q['pareto'])
def test_bad_positive_capacity():
 with pytest.raises(ValueError):frontier([g(2),g(8)],[4,7])
 with pytest.raises(ValueError):frontier([g(8),g(8)],[0,0])
