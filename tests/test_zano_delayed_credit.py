"""Small bounded CPU native delayed-credit controls."""
import pytest
import torch

from tools.probes.zano_research_criticality_b0481df.delayed_credit import qualify, _fit


@pytest.fixture(autouse=True)
def single_thread():
    before=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("delay", [0,12,32])
def test_actual_native_delayed_signed_controls_and_measured_disposable_payer(delay):
    r=qualify(delay=delay)
    assert r["tick"]==r["physiology_tick"]==delay+1
    assert r["observed_zonal_increments"][0]>0
    assert r["observed_zonal_increments"][1:]==[0.]*delay
    assert r["actual_live_debit"]==0.
    for mode,signs in r["results"].items():
        assert signs["0"]["native_actual_l1"]==0.
        assert signs["0"]["native_actual_l2"]==0.
        for sign in (-1,1):
            arm=signs[str(sign)]
            if mode=="trace_off":
                assert arm["native_actual_l1"]==0.
            else:
                assert arm["zonal_contact_delta"][1]*sign>0.
            if mode!="native":
                assert arm["bounded_proposal_l1"]<=.035
            for z in arm["zones"]:
                assert 0<=z["price_cost"]<=z["disposable_atp_debit"]<=z["budget"]
                assert z["atp_after"]>=.2
                assert z["shadow_accepted_l1"]<=z["native_projected_l1"]
            assert arm["zones"][0]["disposable_atp_debit"]==0.
    assert r["results"]["dual_reliability"]["1"]["raw_proposal_l1"]<r["results"]["dual"]["1"]["raw_proposal_l1"]


def test_cut_and_inverted_reliability_control():
    cut=qualify(pulse=False)
    assert sum(cut["observed_zonal_increments"]+cut["observed_recurrent_increments"])==0.
    assert all(arm["native_actual_l1"]==0. and
               all(z["disposable_atp_debit"]==0. for z in arm["zones"])
               for signs in cut["results"].values() for arm in signs.values())
    inv=qualify(inverted=True)
    assert inv["results"]["native"]["1"]["zonal_contact_delta"][0]>0.
    assert inv["results"]["native"]["1"]["zonal_contact_delta"][1]==0.
    for signs in inv["results"].values():
        assert all(arm["zones"][1]["disposable_atp_debit"]==0. for arm in signs.values())


def test_exact_budget_rounding_and_zero_feasible():
    b=torch.tensor([[.5,.5]])
    p=torch.tensor([[.9,.1]])
    x,_,cost,left,debit=_fit(b,p,.31,.11,500.)
    assert cost<=debit<=.11 and left>=.2
    assert torch.equal((x>0),(b>0))
    assert _fit(b,p,.31,0.,500.)[2:]==(0,.31,0)


@pytest.mark.parametrize("kw",[{"delay":33},{"delay":True},{"seed":-1},{"pulse":1}])
def test_bounded_input(kw):
    with pytest.raises(ValueError):
        qualify(**kw)
