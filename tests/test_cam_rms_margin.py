import torch
from ziwago.research.cam_rms_margin import predict_rms
from ziwago.cortex.spiking_language import _update_projector

def test_exact_predicted_rms_native_write():
    x=torch.tensor([.1,.3,-.4]);e=torch.tensor([.7,-.3,-.4]);r=torch.tensor([.01,.09,.04]);W=torch.zeros(3,3)
    predicted,eff=predict_rms(x,e,r,decay=.99,eps=1e-4)
    expected=W.clone().add_(torch.outer(x,eff),alpha=.03)
    _update_projector(W,x,e,.03,optimizer="rmsprop",rms_state=r,rms_decay=.99,rms_eps=1e-4)
    assert torch.equal(r,predicted) and torch.equal(W,expected)
