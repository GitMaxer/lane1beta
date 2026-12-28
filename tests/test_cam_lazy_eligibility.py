"""Lazy packed trace admission, integrity, exact decode, and ownership."""
from types import SimpleNamespace
import dataclasses,torch,pytest
from ziwago.research.cam_eligibility_frames import seal_eligibility
from ziwago.research.cam_lazy_eligibility import (_SCOPE,decode_mesh_pair_if_scoped,
    authorize_lazy_if_scoped,is_authorized_lazy_pair)
from ziwago.organism.trainer_handoff import data_sha256

def test_outside_scope_fails_closed():
    z=torch.zeros(2,8,2);r=torch.ones(8,2)
    assert decode_mesh_pair_if_scoped(object(),z,r,7)==(z,r)
    with pytest.raises(ValueError):decode_mesh_pair_if_scoped(object(),seal_eligibility(z,7,"zonal"),r,7)

def test_actual_carrier_admission_and_one_pair_lifetime():
    z=torch.rand(2,8,2);r=torch.rand(8,2)
    p=seal_eligibility(z,7,"zonal");q=seal_eligibility(r,7,"recurrent")
    mesh=object();loop=object();report=dict(mode="lazy",decoded_pairs=0,peak_live_decoded_bytes=0,peak_live_decoded_tensors=0,authorized_pairs=0)
    state=dict(mesh=mesh,loop=loop,report=report,refs=[],authorized={})
    row=dict(consumed=False,zonal_sha256=data_sha256(z),recurrent_sha256=data_sha256(r));frame=SimpleNamespace(tick_id=7)
    t=_SCOPE.set(state)
    try:
        assert authorize_lazy_if_scoped(loop,frame,p,q,row)
        assert is_authorized_lazy_pair(loop,frame,p,q)
        assert not is_authorized_lazy_pair(loop,frame,dataclasses.replace(p),q)
        with pytest.raises(RuntimeError):authorize_lazy_if_scoped(loop,frame,p,q,row)
        with pytest.raises(ValueError):decode_mesh_pair_if_scoped(mesh,p,q,8)
        dz,dr=decode_mesh_pair_if_scoped(mesh,p,q,7)
        assert data_sha256(z)==data_sha256(dz) and data_sha256(r)==data_sha256(dr)
        assert row["consumed"] and row["decode_exact"]
        assert report["peak_live_decoded_tensors"]==2
        assert report["peak_live_decoded_bytes"]==(z.numel()+r.numel())*4
        with pytest.raises(ValueError):decode_mesh_pair_if_scoped(mesh,p,q,7)
        del dz,dr
        assert all(ref() is None for ref,_ in state["refs"])
    finally:_SCOPE.reset(t)
