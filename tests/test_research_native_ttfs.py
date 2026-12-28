import torch
from ziwago.research.native_ttfs import encode_spikes
def test_delay_invariant_onset_first_features():
    s=torch.zeros(24,3);s[2,0]=1;s[4,1]=1
    d=torch.cat((torch.zeros(5,3),s[:-5]))
    assert torch.equal(encode_spikes(s,2,"first_sensor"),encode_spikes(d,7,"first_sensor"))
    assert not torch.equal(encode_spikes(s,2,"first_abs"),encode_spikes(d,7,"first_abs"))
    assert encode_spikes(s,2,"first_sensor")[2]==0
