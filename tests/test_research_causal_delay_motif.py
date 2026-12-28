import torch,pytest
from ziwago.research.causal_delay_motif import lag_features,ridge_fit
def test_delay_lags_no_future_and_matched_width():
    seq=torch.arange(40.).reshape(10,4);f=lag_features(seq,7,(0,1,3,7))
    assert torch.equal(f,torch.cat([seq[i] for i in (7,6,4,0)]))
    changed=seq.clone();changed[8:]=-500
    assert torch.equal(f,lag_features(changed,7))
    for mode in ("current","bag","shuffle"):assert lag_features(seq,7,mode=mode,permutation=[3,2,1,0]).shape==f.shape
    with pytest.raises(ValueError):lag_features(seq,6)
    assert ridge_fit(torch.eye(4),torch.eye(4)).shape==(4,4)
