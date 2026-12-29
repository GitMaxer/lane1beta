import torch
import pytest
from ziwago.research.cam_ca3_dose import recurrent_field_dose,protected_field_dose
from tests.test_cam_ca3_dose import run


def test_repeated_code_can_be_under_supported():
    xi=torch.tensor([1.,-1.,1.,-1.,1.,-1.,1.,-1.])
    W=torch.zeros(8,8)
    d,m=recurrent_field_dose(W,xi)
    assert d==1 and not m.any()
    W=torch.outer(xi,xi)/8;W.fill_diagonal_(0.)
    d,m=recurrent_field_dose(W,xi)
    assert d==.125 and torch.all(m==.875)


def test_protected_candidate_exact_matrix_and_sign():
    g=torch.Generator().manual_seed(7)
    xi=torch.where(torch.rand(16,generator=g)>.5,1.,-1.)
    bank=torch.where(torch.rand(7,16,generator=g)>.5,1.,-1.)
    W=(bank.T@bank)/16;W.fill_diagonal_(0.);W.clamp_(-1.,1.)
    proposal,_=recurrent_field_dose(W,xi)
    d,r=protected_field_dose(W,xi,bank,17/18,proposal)
    assert d<=proposal and r["attempts"][-1]["lost"]==0
    assert all(x["lost"]>0 for x in r["attempts"][:-1])
    dw=torch.outer(xi,xi)/16;dw.fill_diagonal_(0.)
    actual=(W*(17/18)**d+dw*d).clamp(-1,1)
    assert not bool(((bank*(bank@W.T)>.1)&(bank*(bank@actual.T)<0)).any())


@pytest.mark.parametrize("mode",["field_deficit","field_protected"])
def test_actual_native_field_receipt(mode):
    h,rows,dose=run(mode)
    assert h.n_stored==h.tick_n==12
    assert all(0<=r["dose"]<=r["field_proposal"]<=1 for r in dose[9:])
    if mode=="field_protected":
        assert all(r["expected_auto_sha256"]==rows[i]["after_auto_sha256"] for i,r in enumerate(dose) if r["active"])
