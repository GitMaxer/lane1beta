import math
import pytest
import torch
from tools.probes.deep_research.native_content_pair_budget import pair_proposal
from tools.probes.native_content_role_contrast_v670 import inventory,KNOWN,UNKNOWN_TRAIN,UNKNOWN_TEST


def test_pair_uses_strongest_nonnative_eos_rival_and_norm_bound():
    x=torch.tensor([1.,2.]);scores=torch.tensor([0.,3.,5.,4.]);error=torch.tensor([.9,-.3,-.4,-.2]);d,r=pair_proposal(x,scores,error,.4,0,2)
    assert set(d)=={0,3} and r['rival']==3
    assert torch.equal(d[0],-d[3])
    actual=math.sqrt(sum(float(v.square().sum()) for v in d.values()))
    assert actual<=r['stock_content_budget']+1e-12
    assert math.isclose(actual,r['requested_content_norm'])
    assert float(x.double()@d[0])>0


def test_positive_margin_and_true_stop_no_content_write():
    x=torch.tensor([1.,1.]);s=torch.tensor([3.,0.,1.]);e=torch.tensor([.4,-.2,-.2])
    assert pair_proposal(x,s,e,.2,0,2)[0]=={}
    assert pair_proposal(x,s,e,.2,2,2)[0]=={}
    with pytest.raises(ValueError):pair_proposal(torch.zeros(2),s,e,.2,0,2)


def test_source_roles_are_same_family_and_heldout_disjoint():
    facts,alt,cases,lessons=inventory()
    assert len(facts)==len(alt)==4 and len(lessons['repeat'])==len(lessons['contrast'])==6
    assert lessons['repeat'][-2:]==lessons['contrast'][-2:]
    assert not {p for seq in lessons.values() for p,_ in seq}&{c.prompt for g in ('R','U') for c in cases[g]}
    assert set(KNOWN).isdisjoint(UNKNOWN_TRAIN+UNKNOWN_TEST)
