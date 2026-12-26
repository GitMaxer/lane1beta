import numpy as np
import pytest
from tools.probes.response_twin_envelope import response_twin_envelope


def fixture(n=9,alpha=.1):
    cp=np.zeros((n,2,2))
    ca=cp.copy();ca[:,1,1]=np.arange(1,n+1)*.2
    rp=np.zeros((3,2,2));ra=rp.copy();ra[:,1,1]=[.5,1.8,2.]
    cfg=dict(training_families=["train"],candidate_ids=["A","B"],
             metric_ids=["content_margin","protected_drift"],scales=[1.,2.],
             anchor_sha256="a"*64,protocol_sha256="b"*64,surrogate_sha256="c"*64,
             alpha=alpha,exchangeable_families_declared=True,grid_predeclared=True,
             reserve_actual=ra)
    return (cp,ca,[f"cal{i}" for i in range(n)],rp,["r1","r2","r3"]),cfg


def test_family_max_grid_radius_and_reserve_nonselection():
    args,cfg=fixture()
    out=response_twin_envelope(*args,**cfg)
    assert out["order_statistic_rank"]==9
    assert out["nominal_rank_coverage"]==.9
    assert out["radius"]==pytest.approx(.9)
    assert out["reserve_covered_count"]==2
    assert out["release_permitted"] is False
    # Reserve actual changes observed coverage but not fitted envelope.
    cfg["reserve_actual"]=np.zeros((3,2,2))
    other=response_twin_envelope(*args,**cfg)
    assert other["radius"]==out["radius"]
    assert other["upper"]==out["upper"]
    assert other["reserve_covered_count"]==3


def test_insufficient_families_unbounded_and_overlap_rejected():
    args,cfg=fixture(n=8)
    out=response_twin_envelope(*args,**cfg)
    assert out["status"]=="UNBOUNDED_INSUFFICIENT_CALIBRATION_FAMILIES"
    assert out["radius"] is None
    cfg["training_families"]=["cal0"]
    with pytest.raises(ValueError,match="overlap"):
        response_twin_envelope(*args,**cfg)


def test_one_missing_native_grid_item_fails_closed():
    args,cfg=fixture()
    args=list(args);args[1][0,0,0]=np.nan
    with pytest.raises(ValueError,match="complete finite"):
        response_twin_envelope(*args,**cfg)
