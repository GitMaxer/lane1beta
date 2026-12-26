import numpy as np
import pytest
from tools.probes.response_twin_secant_calibration import calibrate_response_secants


def fixture():
    V=np.eye(3);h=np.array([.1,.1,.1]);A=np.array([[2.,1.],[1.,-1.],[4.,5.]])
    slope=np.broadcast_to(A,(2,3,2)).copy()
    plus=slope*h[None,:,None];minus=-plus
    half=plus/2;minus_half=minus/2
    # Third training direction crosses a threshold: slopes disagree.
    half[:,2]*=2;minus_half[:,2]*=2
    base=np.zeros((2,2));sur=np.zeros_like(slope)
    Z=np.array([[.6,.8,0],[0,0,1.]])
    actual=np.broadcast_to(Z@A,(1,2,2)).copy()
    cfg=dict(validation_directions=Z,surrogate_validation=np.zeros_like(actual),
             native_validation_secants=actual,validation_families=["reserve"],
             anchor_sha256="a"*64,protocol_sha256="b"*64,same_anchor_declared=True)
    return (V,plus,minus,half,minus_half,base,sur,h,[1.,1.],["t1","t2"]),cfg


def test_stable_train_span_and_independent_reserve():
    args,cfg=fixture()
    out=calibrate_response_secants(*args,**cfg)
    assert out["accepted_train_directions"]==[True,True,False]
    assert out["identified_span_rank"]==2
    assert out["validation_blind_fraction"]==pytest.approx([0.,1.])
    assert out["validation_corrected_rmse_in_span"]==pytest.approx(0.,abs=1e-12)
    assert out["validation_baseline_rmse_in_span"]>0
    assert not out["derivative_claimed"] and not out["release_permitted"]
    cfg["native_validation_secants"]+=1
    other=calibrate_response_secants(*args,**cfg)
    assert other["correction_matrix"]==out["correction_matrix"]
    assert other["validation_corrected_rmse_in_span"]>out["validation_corrected_rmse_in_span"]
    cfg["validation_families"]=["t1"]
    with pytest.raises(ValueError,match="overlap"):
        calibrate_response_secants(*args,**cfg)
