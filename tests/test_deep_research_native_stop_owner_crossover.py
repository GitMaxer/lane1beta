import pytest
import torch
from tools.probes.native_stop_owner_crossover_v668 import mixed_weight,score_parts


def test_exact_column_factorization_and_nonmutation():
    a=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
    b=torch.tensor([[7.,8.,9.],[10.,11.,12.]])
    aa=a.clone();bb=b.clone()
    mixed=mixed_weight(a,b,1)
    assert torch.equal(mixed[:,[0,2]],a[:,[0,2]])
    assert torch.equal(mixed[:,1],b[:,1])
    mixed.zero_()
    assert torch.equal(a,aa) and torch.equal(b,bb)
    with pytest.raises(ValueError):mixed_weight(a,b,3)
    with pytest.raises(ValueError):mixed_weight(a,b.double(),1)


def test_score_parts_winning_rival_changes_and_native_tie():
    a=score_parts([12,99,13],torch.tensor([2.,3.,1.]),99)
    b=score_parts([12,99,13],torch.tensor([2.,3.,3.]),99)
    assert a==dict(eos=3.,rival=2.,rival_id=12,margin=1.,winner=99)
    assert b==dict(eos=3.,rival=3.,rival_id=13,margin=0.,winner=99)
    with pytest.raises(ValueError):score_parts([12,99],torch.tensor([float('nan'),1.]),99)
