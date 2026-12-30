"""Independent detached diagnostic tests; no archive or owner needed."""
import itertools
import numpy as np
import pytest
from recovery_diagnostics import follow_recoveries, check_drift, interference, trace_time_coverage

def test_recovery_exhaustive():
    count=0
    for bits in itertools.product((0,1),repeat=10):
        lost=bits[:3];awake=bits[3:6];pre=bits[6:9];late=bits[-1]
        cycles=[dict(lost_before_sleep=["q"]if lost[i]else[],adaptive=["q"]if awake[i]else[],pre=["q"]if pre[i]else[])for i in range(3)]
        follow_recoveries(cycles,["q"]if late else [])
        for i,c in enumerate(cycles):
            restore=bool(lost[i] and awake[i]);unbroken=bool(restore and late and all(awake[i+1:]))
            assert ("q"in c["restored"])==restore and ("q"in c["unbroken_wakes_and_delay"])==unbroken
            assert c["next_pre"]==(None if i==2 else (["q"]if restore and pre[i+1]else[]))
            count+=1
    assert count==3072

def test_interference_exhaustive():
    n=0
    for a0,b0,a1,b1 in itertools.product((-1.,0.,1.),repeat=4):
        assert interference({"x":[a0,b0]},{"x":[a1,b1]})==(["x"]if a0>0 and b0>0 and (a1<=0 or b1<=0)else[])
        n+=1
    assert n==81
    for bad in [{"x":[1.]},{"y":[1.,1.]},{"x":[np.nan,1.]}]:
        with pytest.raises(ValueError):interference({"x":[1.,1.]},bad)

def test_drift_exact_both_positions():
    prior={"a":dict(family="A",exact_eos=True,full_rank=[dict(margin=1.,feature_sha256="word"),dict(margin=1.,feature_sha256="stop")])}
    for x,y in itertools.product((None,-1.,0.,1.),repeat=2):
        checks=[dict(key="a",position=i,before=v,feature=f)for i,(v,f)in enumerate(zip((x,y),("word","stop")))if v is not None]
        d=check_drift(prior,"B",dict(fits=dict(history=dict(checks=checks))),set())
        assert d["scored"]==(["a"]if x is not None and y is not None else[])
        assert d["predicted"]==(["a"]if x is not None and y is not None and (x<=0 or y<=0)else[])
    assert check_drift(prior,"A",None,set())["eligible"]==[]

def test_stored_time_coverage_does_not_claim_observation():
    assert trace_time_coverage(["a","b","c"],{"a":[10,20],"b":[10]},20)=={
       "fresh_stored":["a"],"stale_stored":["b"],"missing_stored":["c"],
       "requested":3,"latest_observation_coverage_known":False}
    for keys,times,tick in [(("a","a"),{},20),(["a"],{"a":[20,10]},20),
            (["a"],{"a":[21]},20),(["a"],{"a":[True]},20),(["a"],{},-1)]:
        with pytest.raises(ValueError):trace_time_coverage(keys,times,tick)

if __name__=="__main__":
    for f in (test_recovery_exhaustive,test_interference_exhaustive,test_drift_exact_both_positions,test_stored_time_coverage_does_not_claim_observation):f()
    print("4 detached tests passed; 3072 recovery,81 interference,16 drift cases")
