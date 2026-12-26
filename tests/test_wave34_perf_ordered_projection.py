"""CPU injection into experimental ordered-projection qualification, no CUDA."""
import torch
import pytest
from ziwago.cortex import ordered_projection as op


@pytest.mark.parametrize('which', ['cpu', 'device'])
def test_qualify_rejects_signed_zero_alias(monkeypatch, which):
    # Real qualify() sees all-zero CPU BLAS results. Inject a bit difference
    # into the other route; torch.equal(+0,-0) is True but bytes differ.
    monkeypatch.setattr(torch, 'randn', lambda shape, **kw: torch.zeros(shape))
    reference = op.ordered_reference
    monkeypatch.setattr(op, 'ordered_cuda', reference)
    def negative_zero(x,w):
        out = reference(x,w)
        assert torch.equal(out, -out)
        return -out
    if which == 'cpu': monkeypatch.setattr(op, 'ordered_reference', negative_zero)
    else: monkeypatch.setattr(op, 'ordered_cuda', negative_zero)
    with pytest.raises(RuntimeError, match='CPU dot order differs' if which=='cpu' else 'Device reduction differs'):
        op.qualify('cpu',rows=4,width=4)


def test_qualify_exact_cpu_surrogate_unchanged(monkeypatch):
    monkeypatch.setattr(torch, 'randn', lambda shape, **kw: torch.zeros(shape))
    monkeypatch.setattr(op, 'ordered_cuda',op.ordered_reference)
    op.qualify('cpu',rows=4,width=4)
    assert op._same_bits(torch.tensor([-0.]), torch.tensor([-0.]))
    assert not op._same_bits(torch.tensor([-0.]), torch.tensor([0.]))
