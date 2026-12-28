from copy import deepcopy
import pytest
from tools.probes.deep_research.paired_teacher_diagnostics import (
    require_paired_case_identity as pair, require_recovery_event_bound as recover,
)
PIN="a"*64

def report():
    return dict(observed_rollout_receipts_verified=True,cases_sha256=PIN,case_count=2,
                rows=[dict(case_id="a",family_id="f"),dict(case_id="b",family_id="f")])

def test_same_qualified_identity():
    assert pair(report(),report(),expected_cases_sha256=PIN) is None

@pytest.mark.parametrize("label",["b"*64,"a"*63,"A"*64,True,None])
def test_same_labels_different_or_malformed_full_digest(label):
    a=report(); b=report(); b["cases_sha256"]=label
    with pytest.raises(ValueError):
        pair(a,b,expected_cases_sha256=PIN)

@pytest.mark.parametrize("key,value",[("case_count",True),("case_count",3),
                                      ("observed_rollout_receipts_verified",1)])
def test_bad_count_and_bool(key,value):
    a=report();b=report();b[key]=value
    with pytest.raises(ValueError):
        pair(a,b,expected_cases_sha256=PIN)

def test_order_duplicate_malformed_family_and_independent_pin():
    a=report()
    for rows in ([a["rows"][1],a["rows"][0]], [a["rows"][0]]*2,
                 [dict(case_id="a",family_id=1),a["rows"][1]],
                 [dict(case_id="a",family_id="g"),a["rows"][1]]):
        b=report();b["rows"]=rows
        with pytest.raises(ValueError):
            pair(a,b,expected_cases_sha256=PIN)
    with pytest.raises(ValueError):
        pair(a,a,expected_cases_sha256="b"*64)

@pytest.mark.parametrize("r,e,x,d,n",[(0,0,0,0,2),(0,0,2,1,2),(1,1,2,1,2),
                                      (2,2,2,1,2),(2,3,3,2,3)])
def test_valid_recovery_aggregate(r,e,x,d,n):
    assert recover(recovered_tokens=r,eventful_positions=e,extra_windows=x,
                   declared_windows=d,positions=n) is None

@pytest.mark.parametrize("r,e,x,d,n",[(1,0,1,1,2),(2,1,2,1,2),(2,2,1,1,2),
                                      (1,1,1,0,2),(0,3,0,1,2),(0,0,3,1,2),
                                      (True,1,1,1,2),(0,True,0,1,2),(-1,1,1,1,2),
                                      (0,0,0,1,65537),(0,0,0,3,2)])
def test_impossible_native_recovered_count(r,e,x,d,n):
    with pytest.raises(ValueError):
        recover(recovered_tokens=r,eventful_positions=e,extra_windows=x,
                declared_windows=d,positions=n)
