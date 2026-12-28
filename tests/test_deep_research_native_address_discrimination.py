import torch
from tools.probes.deep_research.native_address_discrimination import centered_query_scores,rank_diagnostic

def test_contrast_current_sensor_keys_and_ties_without_target_in_score():
    q=torch.tensor([1.,.2,0.])
    keys={1:torch.tensor([1.,.2,0.]),2:torch.tensor([1.,-.2,0.])}
    scores=centered_query_scores(q,keys)
    assert rank_diagnostic(scores["raw"],1)["unique_top1"]
    assert rank_diagnostic(scores["centered"],1)["unique_top1"]
    tied=rank_diagnostic({1:.5,2:.5},1)
    assert tied["rank"]==1 and tied["worst_rank"]==2 and not tied["unique_top1"]
    assert not rank_diagnostic({2:1.},1)["retrieved"]
