"""Night Lab 04: restore must not fabricate a narrative episode clock or ring identity."""
import numpy as np
import pytest
import torch
from ziwago.memory.nsm import NarrativeSelfModule
from test_wave30_physics_contracts import digest


def owner():
    n=NarrativeSelfModule(4,4);n.record_episode(torch.ones(4),100.,.5,.5)
    n.record_episode(-torch.ones(4),5.,-.5,.8)  # legacy declared-time out-of-order admitted
    return n


@pytest.mark.parametrize('name,bad',[('count',2.9),('count',2.),('ptr',2.9),('ptr',torch.tensor(2.)),
 ('d_vec',4.9),('max_episodes',4.9),('count',True),('ptr',np.bool_(True))])
def test_exact_ring_counter_admission(name,bad):
    n=owner();sd=n.export_state_dict();sd[name]=bad
    # Bool cases otherwise become legitimate single-episode pointer/count.
    if name=='count' and isinstance(bad,bool):sd['ptr']=1
    if name=='ptr' and isinstance(bad,np.bool_):sd['count']=1
    before=digest(n)
    with pytest.raises(ValueError,match='integer|counter|shape'):
        n.load_state_dict(sd)
    assert digest(n)==before


@pytest.mark.parametrize('name,bad',[('t',-1.),('v',1.+1e-10),('v',-1.-1e-10),('s',-1e-50),('s',1.+1e-10),('role_key',1.+1e-10),('role_key',0.)])
def test_raw_restored_episode_bounds_checked_before_narrowing(name,bad):
    n=owner();sd=n.export_state_dict();sd[name]=sd[name].double();sd[name].flatten()[0]=bad;before=digest(n)
    with pytest.raises(ValueError,match='timestamp|valence|salience|role_key'):
        n.load_state_dict(sd)
    assert digest(n)==before


@pytest.mark.parametrize('name',['H','t','v','s','role_key','w_self','w_mood'])
def test_restored_complex_receipt_rejected_instead_of_truncating(name):
    n=owner();sd=n.export_state_dict();sd[name]=sd[name].to(torch.complex128)+1j;before=digest(n)
    with pytest.raises(ValueError,match='real'):
        n.load_state_dict(sd)
    assert digest(n)==before


@pytest.mark.parametrize('path',['record','retrieve'])
def test_complex_episode_or_cue_is_not_a_real_bipolar_observation(path):
    n=owner();before=digest(n);x=torch.ones(4,dtype=torch.complex64)*(1+1j)
    with pytest.raises(ValueError,match='real'):
        if path=='record':n.record_episode(x,42.,0.,1.)
        else:n.retrieve(x,100.)
    assert digest(n)==before


def test_valid_legacy_fp32_time_and_exact_numpy_integer_ring_receipts():
    n=owner();sd=n.export_state_dict();sd['t']=sd['t'].float()
    for key in ('count','ptr','d_vec','max_episodes'):sd[key]=np.int64(sd[key])
    restored=NarrativeSelfModule(4,4);restored.load_state_dict(sd)
    assert digest(n)==digest(restored)
    # Preserve out-of-order declared-time semantics; do not infer missing
    # acquisition order time or re-sort the ring behind a caller's back.
    assert restored.retrieve(-torch.ones(4),10.)[0].tolist()==[1]


def test_python_context_retains_explicit_fp32_ingress_under_default_half():
    n=owner();original=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        n.record_episode([1e5,-1e5,1e5,-1e5],42.,.5,.5)
        assert torch.equal(n.H[2],torch.tensor([1e5,-1e5,1e5,-1e5],dtype=torch.float32))
        idx,_=n.retrieve([1e5,-1e5,1e5,-1e5],42.,top_k=1)
        assert idx.tolist()==[2]
    finally:torch.set_default_dtype(original)
