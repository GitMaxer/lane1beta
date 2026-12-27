"""Wave38 causal relay admission at the owner boundary."""
import pytest
import torch

from ziwago.thalamus.relay import ThalamusFO,ThalamicHO
from ziwago.thalamus.trn import TRN
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def sha(owner):return data_sha256(export_runtime_tree(owner))


@pytest.mark.parametrize("extreme",[1.e200,1.e308])
def test_extreme_finite_vigilance_has_saturated_gap_junction_limit(extreme):
    a,b=TRN(3),TRN(3)
    l6=torch.tensor([.1,.2,.3]);sensory=torch.tensor([.2,.1,.4])
    a.step(l6,sensory_drive=sensory,vigilance=1.e100)
    b.step(l6,sensory_drive=sensory,vigilance=extreme)
    # Coupling is effectively zero at both finite levels; owned state identical.
    assert sha(a)==sha(b)


@pytest.mark.parametrize('bad',['dtype','weight'])
def test_trn_failed_candidate_never_publishes_partial_slow_state(bad):
    trn=TRN(3);l6=torch.ones(3)
    if bad=='dtype':l6=l6.double()
    else:trn.w_elec[0,1]=float('nan')
    before=sha(trn)
    with pytest.raises((ValueError,RuntimeError)):
        trn.step(l6,sensory_drive=torch.ones(3),vigilance=.5)
    assert sha(trn)==before


@pytest.mark.parametrize('bad',['shape','nan','spindle'])
def test_fo_bad_gate_rejects_before_boundary_and_spindle_consumption(bad):
    fo=ThalamusFO(3);fo.mark_phrase_boundary();fo.spindle(25)
    if bad=='shape':fo.gate=torch.ones(2)
    elif bad=='nan':fo._gate[0]=float('nan')
    else:fo._spindle_osc[0]=float('nan')
    before=sha(fo)
    with pytest.raises(ValueError):
        fo.step(torch.ones(1,3),ach=.4,ne=.3)
    assert sha(fo)==before


@pytest.mark.parametrize('bad',['dtype','weight'])
def test_ho_failed_open_relay_does_not_publish_winners_or_release(bad):
    ho=ThalamicHO(3,2);l5=torch.ones(1,3)
    if bad=='dtype':l5=l5.double()
    else:ho.w[0,0]=float('nan')
    before=sha(ho)
    with pytest.raises((ValueError,RuntimeError)):
        ho.step(l5,bg_release=.8)
    assert sha(ho)==before
