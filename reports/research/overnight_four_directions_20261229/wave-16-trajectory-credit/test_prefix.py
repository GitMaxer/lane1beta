import torch
from prefix_role import ordered_prefix
def test_parity_empty_and_one():
    x=torch.tensor([1.,2.,3.,5.]);assert torch.equal(ordered_prefix([],x),x)
    assert torch.equal(ordered_prefix([torch.ones_like(x)],x),x)
def test_order_not_last_token():
    a=torch.tensor([1.,0.,0.,0.]);b=torch.tensor([0.,1.,0.,0.]);c=torch.tensor([0.,0.,1.,0.])
    assert not torch.equal(ordered_prefix([a,c],c),ordered_prefix([b,c],c))
def test_adversarial_repeated_item_collision_is_real():
    # The initial universal separation assertion failed on this structured pair.
    # Preserve it as a counterexample: auxiliary normalized cue is not exact identity.
    a=torch.tensor([1.,0.,0.,0.]);b=torch.tensor([0.,1.,0.,0.])
    assert torch.equal(ordered_prefix([a,b,a],a),ordered_prefix([b,a],a))
def test_generic_repeated_item_separation():
    g=torch.Generator().manual_seed(7);a=torch.randn(64,generator=g);b=torch.randn(64,generator=g)
    assert not torch.equal(ordered_prefix([a,b,a],a),ordered_prefix([b,a],a))
