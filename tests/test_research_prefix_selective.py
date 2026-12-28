import torch
from ziwago.research.prefix_selective import observation,decide,fit_policy
def test_prefix_policy_causal_agreement_and_abstention():
    obs=[observation(torch.tensor([.1,.2]),20),observation(torch.tensor([.5,.1]),40),observation(torch.tensor([.6,.1]),60)]
    assert decide(obs,.3,2)=={"selected":0,"tick":60}
    assert decide(obs,.9,2)=={"selected":None,"tick":60}
    p=fit_policy([{"obs":obs,"label":0}]*5);assert p["correct"]==5
