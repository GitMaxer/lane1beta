import torch,numpy as np,pytest
from ziwago.research.cam_native_cue_guard import physical_features,fit_rule,NFEATURES

def test_actual_ec_cue_threshold_and_feature_extent():
    q=torch.linspace(0,1,128).reshape(1,-1)
    t=torch.stack((q-.7,q-.3))
    raw,X,candidate=physical_features(q,t,.25)
    assert torch.equal(raw,(q>=q.mean()).float())
    assert X.shape==(1,128,NFEATURES) and candidate.shape==(1,128)
    assert np.array_equal(candidate[0],((t[:,0]>0)!=(raw[0]>0)).any(0).numpy())
    r=fit_rule(X[candidate],np.arange(candidate.sum())%2,.01)
    assert np.isfinite(r.score(X)).all()
    with pytest.raises(ValueError):physical_features(q,t,1.)
