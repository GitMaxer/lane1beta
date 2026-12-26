"""Bit-exact CPU physical-kernel and legacy state fixtures (no GPU)."""
from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch

from ziwago.config import USNeuronCfg, USSynapseCfg, ZoneCfg
from ziwago.core.multirate import MinicolumnStateHierarchy
from ziwago.cortex import column as cm
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def _bits(t):
    return t.detach().contiguous().view(torch.uint8)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('release_values', [[0., -0., 0., 0.], [-1., -2., -0., -3.],
    [float('nan'), 1., 0., 0.], [0., .3, -1., 1.], [1., 2., float('inf'), -1.]])
def test_ejection_bytes_owner_and_version(dtype, release_values):
    # Include out-of-range values and noncanonical floating bit patterns. In
    # the inactive branch no resource clamping (nor normalization) is allowed.
    raw = torch.tensor([[-0.0, float('nan'), .01], [-.3, .4, 1.5],
                        [float('inf'), float('-inf'), .3], [0., .05, 1.]], dtype=dtype)
    if dtype == torch.float32:
        raw.view(torch.int32)[0, 1] = 0x7FC01234
    else:
        raw.view(torch.int64)[0, 1] = 0x7FF8000000001234
    release = torch.tensor(release_values, dtype=dtype)
    ref, got = raw.clone(), raw.clone()
    v1, v2 = ref._version, got._version
    ptr = got.data_ptr()
    cm._volume_ejection_reference(ref, release)
    cm._apply_volume_ejection(got, release)
    assert got.data_ptr() == ptr and ref._version - v1 == got._version - v2 == 1
    assert torch.equal(_bits(ref), _bits(got))
    if not bool(release.max() > 0.):
        assert torch.equal(_bits(raw), _bits(got))


def test_ejection_fallback_matches_mixed_dtype_noncontiguous_and_invalid_geometry():
    raw = torch.arange(16, dtype=torch.float32).reshape(4,4).transpose(0,1)/10
    for release in (torch.zeros(4, dtype=torch.float64), torch.tensor([0., .3, 0., 1.]),
                    torch.zeros(1,4), torch.empty(0)):
        ref, got = raw.clone(), raw.clone()
        err = None
        try:
            cm._volume_ejection_reference(ref, release)
        except Exception as exc:
            err = (type(exc), str(exc))
        if err is not None:
            with pytest.raises(err[0]) as caught:
                cm._apply_volume_ejection(got, release)
            assert str(caught.value) == err[1]
        else:
            cm._apply_volume_ejection(got, release)
        assert torch.equal(_bits(ref), _bits(got)) and ref._version == got._version


# Literal former implementation: oracle for restore defaults and physical tick.
def _eager_restore_reference(self):
    for name, default in self._RESTORE_DEFAULTS.items():
        if not hasattr(self, name):
            setattr(self, name, default)
    n_tiles, n_neurons = int(self.n_tiles), int(self.n_neurons)
    for name, value in (
        ("pending_wakeup_v", torch.full((n_neurons,), float(self.e_l), dtype=torch.float32)),
        ("pending_wakeup_adapt", torch.zeros(n_neurons, dtype=torch.float32)),
        ("pending_wakeup_valid", torch.zeros(n_neurons, dtype=torch.bool)),
        ("tile_sleep_conductances_known", torch.zeros(n_tiles, dtype=torch.bool)),
        ("g_ampa_sleep", torch.zeros(n_neurons, dtype=torch.float32)),
        ("g_nmda_sleep", torch.zeros(n_neurons, dtype=torch.float32)),
        ("g_gaba_sleep", torch.zeros(n_neurons, dtype=torch.float32)),
        ("adapt_sleep", torch.zeros(n_neurons, dtype=torch.float32)),
        ("v_sleep", torch.full((n_neurons,), float(self.e_l), dtype=torch.float32)),
    ):
        if not hasattr(self, name):
            setattr(self, name, value)


@pytest.mark.parametrize('missing', [(), ('pending_wakeup_v',),
    ('g_ampa_sleep','g_nmda_sleep','g_gaba_sleep','tile_sleep_conductances_known'),
    ('pending_wakeup_adapt','pending_wakeup_valid','adapt_sleep','v_sleep','total_exact_wakeups')])
def test_restore_defaults_exact_and_preserve_owned_tensors(missing):
    h = MinicolumnStateHierarchy(35)
    h.v_sleep.fill_(-60)
    for name in missing:
        delattr(h, name)
    ref = copy.deepcopy(h)
    existing = {k:v for k,v in vars(h).items() if torch.is_tensor(v)}
    _eager_restore_reference(ref)
    h._ensure_restore_fields()
    assert data_sha256(export_runtime_tree(h)) == data_sha256(export_runtime_tree(ref))
    assert all(getattr(h,k) is v for k,v in existing.items())
    # An initialized hierarchy must no longer allocate these unused tensors.
    with patch('torch.zeros', side_effect=AssertionError('unexpected default allocation')), \
         patch('torch.full', side_effect=AssertionError('unexpected default allocation')):
        h._ensure_restore_fields()


@pytest.mark.parametrize('n,batch', [(35,1),(1024,3)])
def test_restore_fast_path_real_multirate_mixed_physics(n,batch):
    gen = torch.Generator().manual_seed(971)
    h = MinicolumnStateHierarchy(n, causal_check_interval=16)
    ref = copy.deepcopy(h)
    for tick in range(64):
        aff = torch.randn(batch,n,generator=gen)*.01
        spk = torch.zeros_like(aff)
        if tick%32>=23:
            aff[:,::17]=.2; spk[:,::19]=1
        if tick%31==28: aff[0,-1]=float('nan')
        v = torch.randn(batch,n,generator=gen)-70
        ad = torch.rand(batch,n,generator=gen)
        conductances = {} if tick<32 else {k:torch.rand(batch,n,generator=gen) for k in ('g_ampa','g_nmda','g_gaba')}
        arg = (tick,aff,spk,v,ad)
        with patch.object(MinicolumnStateHierarchy, '_ensure_restore_fields', _eager_restore_reference):
            a = ref.update_tiers(*arg, **conductances)
        b = h.update_tiers(*arg, **conductances)
        assert a == b
        assert data_sha256(export_runtime_tree(h)) == data_sha256(export_runtime_tree(ref))
    assert h.total_exact_wakeups > 0


@pytest.mark.parametrize('learn,telemetry', [(False,False),(False,True),(True,False),(True,True)])
def test_actual_column_transition_preserves_state_and_output(learn, telemetry):
    col = cm.CorticalColumn(ZoneCfg(name='SENS', g=.5, n_neurons=32,
        n_pv=4, n_sst=4, n_vip=4), 64, 32, USNeuronCfg(stochastic=False),
        USSynapseCfg(density=1.), seed=73, collect_telemetry=telemetry)
    col.reset_state(1, device='cpu')
    ref = copy.deepcopy(col)
    gen = torch.Generator().manual_seed(99)
    for tick in range(8):
        release = torch.zeros(32)
        if tick in (2,5): release[::5]=.5
        for owner in (col,ref): owner._vol_eject = release.clone()
        x = torch.rand(1,64,generator=gen)
        fb = torch.rand(1,32,generator=gen)
        with patch.object(cm, '_apply_volume_ejection', cm._volume_ejection_reference), \
             patch.object(MinicolumnStateHierarchy, '_ensure_restore_fields', _eager_restore_reference):
            a = ref.step(x,fb,f_mod=.5,vip_mod=.2,learn=learn)
        b = col.step(x,fb,f_mod=.5,vip_mod=.2,learn=learn)
        for k in ('s','error','l5_drive','v_s','ca','rate_d','formal_l5_drive'):
            assert torch.equal(_bits(getattr(a,k)), _bits(getattr(b,k))), k
        assert data_sha256(export_runtime_tree(col)) == data_sha256(export_runtime_tree(ref))


@pytest.mark.parametrize('name', ['f_mod','vip_mod','ach','ne','da_phasic'])
@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-float('inf')])
def test_direct_column_nonfinite_scalar_modulator_rejected_before_physical_write(name,bad):
    col=cm.CorticalColumn(ZoneCfg(name='SENS',g=.5,n_neurons=32,n_pv=4,n_sst=4,n_vip=4),64,32,
        USNeuronCfg(stochastic=False),USSynapseCfg(density=1.),seed=73)
    col.reset_state(1,device='cpu')
    kwargs={'f_mod':.5,'vip_mod':.2}
    if name in kwargs:kwargs[name]=bad
    else:col._mod_ctx={name:bad}
    before=data_sha256(export_runtime_tree(col))
    with pytest.raises(ValueError,match=f'{name} must be finite'):
        col.step(torch.ones(1,64),torch.ones(1,32),learn=True,**kwargs)
    assert data_sha256(export_runtime_tree(col))==before
