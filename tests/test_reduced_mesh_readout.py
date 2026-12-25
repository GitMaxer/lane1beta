from types import SimpleNamespace
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cortex.reduced_mesh_readout import ReducedMeshReadout

def test_full_group_conservation_and_gradients():
    torch.manual_seed(19)
    z,n=3,128
    mesh=CorticalSynapticMesh(z,n,seed=19)
    loop=CoincidenceLanguageLoop(SimpleNamespace(n_in=64,n_columns=z,neurons_per_column=n))
    loop.ensure_tokens([1,2,3])
    head=ReducedMeshReadout(mesh,loop,groups=16)
    a=torch.rand(2,8,z,n)*.6
    g=torch.softmax(torch.rand(2,8,z),dim=-1)
    x=torch.randn(2,8,64)
    old=mesh.zone_connection_weights.clone()
    logits,f,mask,mass=head(a,g,x)
    assert logits.shape==(2,8,3) and f.shape==(2,8,516)
    assert torch.isfinite(f).all() and mask.any()
    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,3),torch.randint(0,3,(16,)))
    loss.backward()
    for p in (head.zone_logits,head.rec_logits,head.projector):
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert torch.equal(mesh.zone_connection_weights,old)
    assert torch.allclose(head.mesh_matrices()[0].sum(-1),torch.ones(z,n)/8)
    candidates=head.candidates();assert (candidates['mesh']['zone_connection_weights']>0).all()

def test_eventless_is_zero_even_if_afferent_nonzero():
    z,n=2,128
    mesh=CorticalSynapticMesh(z,n,seed=2)
    loop=CoincidenceLanguageLoop(SimpleNamespace(n_in=64,n_columns=z,neurons_per_column=n))
    loop.ensure_tokens([0,5])
    model=ReducedMeshReadout(mesh,loop,groups=16)
    logits,f,mask,mass=model(torch.zeros(1,3,z,n),torch.ones(1,3,z)/2,torch.randn(1,3,64))
    assert not mask.any() and not f.any() and not logits.any()
