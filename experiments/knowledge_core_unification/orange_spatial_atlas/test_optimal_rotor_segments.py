import itertools
import numpy as np
from .adaptive_rotor_segments import prefix,segment_error,encode
from .optimal_rotor_segments import costs,solve,encode_plan,wire_error,qualified

def test_costs_and_exact_dp():
    p=prefix(np.random.default_rng(42).normal(size=(12,3))*.75)
    s,m=costs(p)
    for i in range(12):
        for j in range(i+1,13):
            e=segment_error(p,i,j)
            assert abs(s[i,j]-e@e)<1e-11
            assert abs(m[i,j]-e.max())<1e-11
    plan=solve(s,m,6)
    for k in range(1,7):
        brute=min(sum(s[a,b]for a,b in zip((0,)+p,p+(12,)))for p in itertools.combinations(range(1,12),k-1))
        assert abs(plan.scores[k]-brute)<1e-11
        code=encode_plan(p,plan,k)
        d=(code.reconstruct()*p.inv()).magnitude()
        assert abs(d@d-brute)<1e-10
    q=solve(s,m,12,max_error=.2)
    code,e=qualified(p,q,rms=.1,max_error=.2)
    assert e['rmse']<=.1 and e['max']<=.2
    assert len(code.ends)<=12
    assert qualified(p,solve(s,m,1,max_error=0),rms=0,max_error=0)==(None,None)

def test_pi_and_zero_and_equal_budget():
    p=prefix(np.array([[np.pi/2,0,0],[np.pi/2,0,0],[0.,0.,0.],[0,.2,0],[-.2,0,0]]))
    s,m=costs(p)
    assert abs(s[0,2]-segment_error(p,0,2)@segment_error(p,0,2))<1e-10
    pl=solve(s,m,4);o=wire_error(p,encode_plan(p,pl,2));g=wire_error(p,encode(p,2,adaptive=True))
    assert o['bytes']==g['bytes'] and o['rmse']<=g['rmse']+1e-6
