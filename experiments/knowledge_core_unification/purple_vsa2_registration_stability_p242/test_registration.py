import torch
from experiments.knowledge_core_unification.purple_vsa2_registration_stability_p242.registration import append_only
from ziwago.cortex.spiking_language import SpikingLanguageLoop

class Loop:
    def __init__(self):
        self.learning_enabled=True;self.token_ids=[1,2];self.token_to_col={1:0,2:1};self.d_features=4;self.w_projector=torch.tensor([[2.,0.],[0.,3.],[1.,0.],[0.,1.]]);self.generator=torch.Generator().manual_seed(7)

def test_old_bytes_and_new_columns():
    a,b=Loop(),Loop();old=b.w_projector.clone();SpikingLanguageLoop.ensure_tokens(a,[3,4]);append_only(b,[3,4]);assert not torch.equal(a.w_projector[:,:2],old);assert torch.equal(b.w_projector[:,:2],old);assert torch.allclose(a.w_projector[:,2:],b.w_projector[:,2:],rtol=0,atol=1e-7);assert a.token_ids==b.token_ids==[1,2,3,4]
    stable=b.w_projector.clone();append_only(b,[3,4]);assert torch.equal(stable,b.w_projector)
