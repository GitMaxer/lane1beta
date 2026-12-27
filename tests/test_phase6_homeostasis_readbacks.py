"""Original reduction arithmetic, not FP64 pre-reduction promotion."""
from copy import deepcopy
import math

import pytest
import torch

from ziwago.config import USSynapseCfg
from ziwago.core import synapse as syn
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))]


def make_synapse(seed, dtype, device, scenario):
    owner = syn.GenesisSynapse(13, 11, USSynapseCfg(density=1.), seed=seed)
    # Keep all native tensor attributes on the same owner device, retaining
    # integral flags and independent integer counters.
    for key, value in vars(owner).copy().items():
        if isinstance(value, torch.Tensor):
            setattr(owner, key, value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype))
    owner.w_slow[0].mul_(.21)
    owner.w_slow[1].mul_(2.4)
    owner.w_slow[2].zero_()
    owner.mask[3].fill_(False)
    owner.w_slow[3].zero_()
    owner.enable_scaffold = True
    owner.scaffold_state[4].fill_(syn.SCAFFOLD_HARD)
    owner.target_row_norm[5].fill_(0.)
    if scenario == 'pathology':
        owner.w_fast[0, 0] = float('inf')
        owner.w_slow[6, 0] = float('nan')
    elif scenario == 'no_target':
        owner.target_row_norm = None
    elif scenario == 'no_valid':
        owner.target_row_norm.zero_()
    elif scenario == 'disabled':
        owner.learning_enabled = False
    return owner


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize('scenario', ['applied', 'no_budget', 'pathology', 'no_target', 'no_valid', 'disabled'])
def test_actual_homeostasis_matches_original_scalar_receipts(monkeypatch, device, dtype, scenario):
    packed = make_synapse(29, dtype, device, scenario)
    original = deepcopy(packed)
    kwargs = {'sigma_factor': 1.13, 'rate': 0. if scenario == 'no_budget' else .51}
    # Force packing on CPU as well, so CPU CI exercises the CUDA transfer
    # grouping implementation rather than only testing the CPU fallback.
    with monkeypatch.context() as patch:
        patch.setattr(syn, '_scalar_readbacks', syn._packed_scalar_readbacks)
        actual = packed.homeostatic_scale(**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(syn, '_scalar_readbacks', lambda *v: [t.item() for t in v])
        reference = original.homeostatic_scale(**kwargs)
    assert data_sha256(actual) == data_sha256(reference)
    assert data_sha256(export_runtime_tree(packed)) == data_sha256(export_runtime_tree(original))
    if scenario == 'applied':
        assert actual['status'] == 'applied'
        assert actual['rows_protected'] == 1 and actual['rows_without_edges'] == 1
    elif scenario == 'pathology':
        assert actual['weight_explosion'] and actual['nonfinite_weight_count'] == 2


@pytest.mark.parametrize('device', DEVICES)
def test_reduce_before_pack_float32_and_int64_exact(device):
    floats = torch.tensor([.1, .2, .4, .8, 1.6], dtype=torch.float32, device=device)
    native = floats.mean()
    assert float(native.item()) != float(floats.double().mean().item())
    assert syn._packed_scalar_readbacks(native, floats.max()) == [native.item(), floats.max().item()]
    big = torch.tensor(2**54 + 1, dtype=torch.int64, device=device)
    assert syn._packed_scalar_readbacks(big, big-2) == [2**54+1, 2**54-1]
    # No automatic common dtype if caller hands over mixed scalars.
    assert syn._packed_scalar_readbacks(big, native) == [2**54+1, native.item()]
    # Legacy one-element restored counters are valid .item() inputs.
    assert syn._packed_scalar_readbacks(big, (big-2).reshape(1)) == [2**54+1, 2**54-1]
    negzero = torch.tensor(-0., device=device)
    assert math.copysign(1., syn._packed_scalar_readbacks(negzero, floats.max())[0]) == -1.


def test_cpu_no_packing_overhead(monkeypatch):
    def forbidden(*values):
        raise AssertionError('CPU has no D2H transfer to pack')
    monkeypatch.setattr(syn, '_packed_scalar_readbacks', forbidden)
    assert syn._scalar_readbacks(torch.tensor(17), torch.tensor(19)) == [17, 19]


def pdsr_fixture(seed, device, telemetry=True):
    owner = syn.GenesisSynapse(13, 11, USSynapseCfg(density=.65), seed=seed,
                               collect_telemetry=telemetry)
    for key, value in vars(owner).copy().items():
        if isinstance(value, torch.Tensor):
            setattr(owner, key, value.to(device=device))
    owner.block_size = 4
    # Int64 counters beyond FP64 exact integer range must survive telemetry.
    owner.cumulative_useful_nnz.fill_(2**54 + 1)
    owner.cumulative_updated_nnz.fill_(2**54 + 3)
    return owner


def pdsr_step(owner, device, scenario):
    g = torch.Generator().manual_seed(7)
    x = torch.rand(3, 13, generator=g).to(device)
    hint = torch.full((3, 11), .2, device=device)
    if scenario == 'silent': x.zero_()
    elif scenario == 'closed': hint.fill_(-.9)
    elif scenario == 'mixed':
        hint[0].fill_(-.9); hint[1, 0:4] = -.9; x[:, ::2] = 0.
    elif scenario == 'nan_hint': hint[1, 2:5] = float('nan')
    return owner.drive_pdsr(x, hint, return_transmission_gate=True)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('telemetry', [False, True])
@pytest.mark.parametrize('scenario', ['silent', 'closed', 'mixed', 'full', 'nan_hint'])
def test_pdsr_native_drive_and_integer_telemetry(monkeypatch, device, telemetry, scenario):
    owner = pdsr_fixture(17, device, telemetry)
    original = deepcopy(owner)
    with monkeypatch.context() as patch:
        patch.setattr(syn, '_scalar_readbacks', syn._packed_scalar_readbacks)
        output = pdsr_step(owner, device, scenario)
        receipt = owner.get_telemetry()
    with monkeypatch.context() as patch:
        patch.setattr(syn, '_scalar_readbacks', lambda *v: [t.item() for t in v])
        expected = pdsr_step(original, device, scenario)
        reference = original.get_telemetry()
    assert data_sha256((output, receipt, export_runtime_tree(owner))) == data_sha256(
        (expected, reference, export_runtime_tree(original)))
    if telemetry:
        assert receipt['cumulative_updated_nnz'] == 2**54+3
        assert receipt['cumulative_useful_nnz'] == int(owner.cumulative_useful_nnz.item())
