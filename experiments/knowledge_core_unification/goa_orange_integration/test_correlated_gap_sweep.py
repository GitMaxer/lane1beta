from fractions import Fraction as F
import numpy as np
from .correlated_interval_set import _ideal_normalized,_ideal_normalized_sweep,correlated_gap_bounds

def test_exact_sweep_equals_exhaustive_mathematical_extrema():
    rng=np.random.default_rng(27831)
    for n in (1,2,3,6,12):
        for i in range(20):
            a=rng.integers(-8,8,n);b=a+rng.integers(0,8,n)
            divisor=10**14 if i%4==0 else 4
            L=tuple(F(int(x),divisor)for x in a);H=tuple(F(int(x),divisor)for x in b)
            for j in range(n):
                assert _ideal_normalized(j,L,H)==_ideal_normalized_sweep(j,L,H)
def test_exact_float_output_sweep_and_reference():
    rng=np.random.default_rng(27833)
    for n in (2,4,8):
        for _ in range(10):
            l=rng.uniform(-2,3,n);h=l+rng.uniform(0,1,n)
            assert correlated_gap_bounds(tuple(l),tuple(h),'normalized_gap',engine='reference')==correlated_gap_bounds(tuple(l),tuple(h),'normalized_gap',engine='sweep')
