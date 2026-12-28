import pytest
from ziwago.research.temporal_anchor_identity import rank_identities,select
def test_phase_alignment_and_any_match():
    cat={0:(0,0),1:(0,1),2:(0,2),3:(1,0),4:(1,1),5:(1,2)}
    q={0:{1:.8,3:.4},1:{2:.8,4:.4},2:{0:.8,5:.4}}
    assert rank_identities(q,cat,"aligned_mean")[0][0]==1
    assert rank_identities(q,cat,"any_mean")[0][0]==0
    assert select(rank_identities(q,cat,"any_mean"),.4,.1)==0
def test_refuse_unknown():
    with pytest.raises(ValueError):rank_identities({0:{999:1.},1:{},2:{}},{0:(0,0),1:(0,1),2:(0,2)},"middle")
