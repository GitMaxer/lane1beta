"""Wave33 reference kernels copied from 2f5e76a and real CPU regression fixtures."""
from __future__ import annotations

import copy
import math
from typing import Optional
from unittest.mock import patch

import pytest
import torch

from ziwago.config import USSynapseCfg, USNeuronCfg, ZoneCfg
from ziwago.core import synapse as sy
from ziwago.core.synapse import (GenesisSynapse, SCAFFOLD_PLASTIC, SCAFFOLD_SOFT, SCAFFOLD_HARD,
    _gather_logical_flat, _batch_mean, _elapsed_time, _exp_decay, _lsc_before, _lsc_after)
from ziwago.cortex.column import CorticalColumn
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

# Literal former kernels, independent of modified branches.
def _bounded_masked_sample_reference(values: torch.Tensor, mask: torch.Tensor,
                           max_samples: int):
    """Preserve the existing deterministic masked sampling policy."""
    if type(max_samples) is not int or max_samples < 1:
        raise ValueError("max_samples must be a positive integer")
    values, mask = values.detach(), mask.detach()
    n = values.numel()
    if n != mask.numel():
        raise ValueError("values and mask must have the same number of elements")
    if values.device != mask.device:
        raise ValueError("values and mask must be on the same device")
    if n == 0:
        return None
    # Keep the existing fast reduction for boolean masks. For other dtypes,
    # count nonzero entries without allocating a full boolean conversion.
    active_count = int((mask.sum() if mask.dtype == torch.bool
                        else torch.count_nonzero(mask)).item())
    if active_count == 0:
        return None
    if active_count <= max_samples:
        if values.is_contiguous() and mask.is_contiguous() and mask.dtype == torch.bool:
            sample = values.view(-1)[mask.view(-1)].abs()
        else:
            parts = []
            for start in range(0, n, max_samples):
                indices = torch.arange(start, min(n, start + max_samples),
                                       device=mask.device)
                selected = indices[_gather_logical_flat(mask, indices).bool()]
                if selected.numel():
                    parts.append(_gather_logical_flat(values, selected).abs())
            sample = torch.cat(parts)
    else:
        stride = max(1, math.ceil(n / max_samples))
        indices = torch.arange(0, n, stride, device=mask.device)[:max_samples]
        selected = indices[_gather_logical_flat(mask, indices).bool()]
        sample = _gather_logical_flat(values, selected).abs()
        if sample.numel() == 0:
            for start in range(0, n, max_samples):
                indices = torch.arange(start, min(n, start + max_samples),
                                       device=mask.device)
                selected = indices[_gather_logical_flat(mask, indices).bool()]
                if selected.numel():
                    sample = _gather_logical_flat(values, selected).abs()
                    break
    return sample



def _decay_weight_reservoirs_reference(self, dt: float, *, path: str = "clock") -> None:
    """Apply passive decay without eroding explicit pins or SOFT/HARD weights.

    Preserve the existing arithmetic/dtype of each unpinned legacy path.
    """
    if self._has_weight_protection():
        decay_mask = ~self._protected_weight_mask()
        if self.enable_scaffold:
            decay_mask &= self.scaffold_state == SCAFFOLD_PLASTIC
            if path == "legacy_active":
                plastic = decay_mask.float()
                self.w_fast.mul_(plastic * (0.9995 ** dt) + (1.0 - plastic))
                self.w_slow.mul_(plastic * (self.cfg.decay ** dt) + (1.0 - plastic))
                return
            if path == "legacy_quiet":
                decay_mask &= self.mask
            if path == "clock":
                self.w_fast.mul_(torch.where(decay_mask, 0.9995 ** dt, 1.0))
                self.w_slow.mul_(torch.where(decay_mask, self.cfg.decay ** dt, 1.0))
                return
        self.w_fast.mul_(torch.where(decay_mask, torch.full_like(self.w_fast, 0.9995 ** dt),
                                     torch.ones_like(self.w_fast)))
        self.w_slow.mul_(torch.where(decay_mask, torch.full_like(self.w_slow, self.cfg.decay ** dt),
                                     torch.ones_like(self.w_slow)))
    else:
        self.w_fast.mul_(0.9995 ** dt)
        self.w_slow.mul_(self.cfg.decay ** dt)


def advance_time_reference(self, dt: float = 1.0,
                 s_pre: Optional[torch.Tensor] = None,
                 s_post: Optional[torch.Tensor] = None,
                 decay_weights: Optional[bool] = None,
                 plasticity_enabled: Optional[bool] = None,
                 spend_resource: Optional[bool] = None,
                 pre_active: Optional[bool] = None) -> None:
    """External elapsed-time update, after forward and before any teaching.

    Pre/post activity enters traces once here, even without teaching. The
    same presynaptic activity also spends short-term resource independently
    of the learning gate. Plasticity-owned
    structural traces can be frozen for speculative inference. Every
    decaying state uses its continuous-time exponential constant; no
    forward or RNG is performed.

    ``pre_active`` — готовое хостовое решение «есть ли пресинаптические
    события» для гейта расхода ресурса (max по батч-усреднённому s_pre).
    Передаётся батчем по зонам из _advance_synaptic_clock: одна общая
    редукция на такт вместо неявного float(x.max()) внутри каждого синапса.
    None — прежнее поведение с внутренней редукцией.
    """
    dt = _elapsed_time(dt)
    if dt == 0.0:
        return
    c = self.cfg
    x = torch.zeros_like(self.z_pre) if s_pre is None else s_pre.detach()
    post = torch.zeros_like(self.z_post) if s_post is None else s_post.detach()
    # A singleton mean is a copy. Preserve the independence of the input
    # even when a caller passed an alias of a trace modified below.
    x = (x[0].clone() if x.shape == (1, self.n_pre) and x.is_floating_point()
         else _batch_mean(x, self.n_pre, name="s_pre"))
    post = (post[0].clone() if post.shape == (1, self.n_post) and post.is_floating_point()
            else _batch_mean(post, self.n_post, name="s_post"))
    # Заморозка следов в read-only оценке. tag/eligibility/spine_age/
    # spine_health НЕ участвуют в прямом проходе (эффективный вес — это
    # w_slow + w_fast, маска, u_syn и stp_gain), поэтому в оценке, где
    # обучение выключено, их старение не влияет ни на ответ, ни на
    # достоверность. Замер 16.11: без этой заморозки «лёгкий» снимок не
    # мог быть лёгким — четыре буфера по 4.19 МБ на синапс менялись на
    # каждом тике и требовали клона (537 МБ на 32 синапса).
    # u_syn стареет всегда: он входит в эффективный вес и влияет на ответ.
    should_age_traces = bool(getattr(self, "learning_enabled", True))
    if plasticity_enabled is not None:
        should_age_traces = should_age_traces and bool(plasticity_enabled)
    if should_age_traces:
        self.tag.mul_(_exp_decay(dt, 2000.0, name="tag_tau"))
        self.eligibility.mul_(_exp_decay(dt, 1000.0, name="eligibility_tau"))
    trace_decay = _exp_decay(dt, c.tau_x, name="tau_x")
    self.z_pre.mul_(trace_decay).add_(x)
    self.z_post.mul_(trace_decay).add_(post)
    ref_decay = _exp_decay(dt, 500.0, name="rate_trace_tau")
    self.r_err.mul_(ref_decay)
    self.r_pre.mul_(ref_decay)
    if should_age_traces:
        self.spine_age.add_(self._mask_float(), alpha=dt)
        self.spine_health.mul_(math.exp(dt * math.log(0.998)))
    # Frozen evaluation must not erode learned weights; traces still age.
    should_decay_weights = bool(getattr(self, "learning_enabled", True))
    if decay_weights is not None:
        should_decay_weights = should_decay_weights and bool(decay_weights)
    if should_decay_weights:
        _lsc = _lsc_before(self, "decay")
        self._decay_weight_reservoirs(dt)
        _lsc_after(_lsc, self)
    gln_rate = float(getattr(self, "glutamine_rate", 1.0))
    recovery = 1.0 - math.exp(-dt * max(0.0, gln_rate) / 500.0)
    self.u_syn.mul_(1.0 - recovery).add_(recovery).clamp_(0.05, 1.0)
    if self.enable_het_syn and should_age_traces:
        self.step_het_syn_traces(x, dt=dt, adapt_tau=bool(getattr(self, "learning_enabled", True)))
    should_spend_resource = (
        bool(getattr(self, "externally_clocked", False))
        if spend_resource is None else bool(spend_resource))
    if should_spend_resource and (
            pre_active if pre_active is not None else float(x.max()) > 0.0):
        # Vesicle resources are consumed by presynaptic transmission. A
        # postsynaptic spike is not required for release, and coupling
        # depletion to post activity made the read-only path silent for
        # subthreshold events that still traverse the synapse.
        spent = (x.unsqueeze(0) * self.mask).clamp(0.0, 1.0)
        self.u_syn.sub_(spent, alpha=0.15).clamp_(min=0.05)
    if self.enable_scaffold and self.chabc_window_ticks > 0:
        self.chabc_window_ticks = max(0, self.chabc_window_ticks - dt)


def _bits(t):
    return t.detach().contiguous().view(torch.uint8)


@pytest.mark.parametrize('mask_dtype',[torch.bool,torch.int8,torch.int64,torch.float16,torch.bfloat16,torch.float32,torch.float64,torch.complex64])
@pytest.mark.parametrize('layout',['transpose','stride','expanded'])
def test_sparse_mask_coordinate_gather_exact_sample(mask_dtype,layout):
    g=torch.Generator().manual_seed(971)
    values=torch.randn(33,39,generator=g)
    mask=(torch.rand(33,39,generator=g)<.07).to(mask_dtype)
    if mask_dtype.is_floating_point or mask_dtype.is_complex:
        mask[0,0]=float('nan');mask[1,0]=-1
    values.view(torch.int32)[0,0]=0x7FC01234
    values.view(torch.int32)[1,0]=-2147483648
    if layout=='transpose': values,mask=values.T,mask.T
    elif layout=='stride': values,mask=values[:,::2],mask[:,::2]
    else: values,mask=values[:1].expand(4,-1),mask[:1].expand(4,-1)
    for budget in (9,250,1000):
        a,b=_bounded_masked_sample_reference(values,mask,budget),sy._bounded_masked_sample(values,mask,budget)
        if a is None: assert b is None
        else: assert b.shape==a.shape and torch.equal(_bits(a),_bits(b))


def test_masked_quantile_logical_order_and_different_shape_fallback():
    x=torch.arange(80,dtype=torch.float64).reshape(8,10).T
    m=torch.zeros(8,10,dtype=torch.bool);m[::2,::2]=True;m=m.T
    for mask in (m,m.reshape(2,40),m.to(torch.int32),m.T):
        for cap in (4,20,80):
            a=_bounded_masked_sample_reference(x,mask,cap);b=sy._bounded_masked_sample(x,mask,cap)
            assert torch.equal(_bits(a),_bits(b))
            q=(.1,.37,.9)
            assert sy.bounded_masked_quantiles(x,mask,q,cap)==tuple(float(torch.quantile(a,v)) for v in q)


def _syn(n=64,enable=True,pin=False,full=True):
    s=GenesisSynapse(n,n,USSynapseCfg(density=1.0 if full else .3),seed=13)
    s.enable_scaffold=enable
    if pin:s.pinned_block_mask=torch.zeros_like(s.mask)
    return s


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64])
def test_singleton_clock_mean_restores_original_signed_zero(dtype):
    s=GenesisSynapse(2,2,USSynapseCfg(density=1.0))
    s.z_pre.fill_(-0.);s.z_post.fill_(-0.)
    x=torch.tensor([[-0.,-0.]],dtype=dtype)
    ref=copy.deepcopy(s)
    # Original true batch mean returns +0; use 1-D mean result to avoid
    # the later erroneous clone path in the base-commit reference fixture.
    advance_time_reference(ref,1.,x.mean(0),x.mean(0),decay_weights=False,plasticity_enabled=False,spend_resource=False)
    s.advance_time(1.,x,x,decay_weights=False,plasticity_enabled=False,spend_resource=False)
    assert not bool(torch.signbit(s.z_pre).any()) and not bool(torch.signbit(s.z_post).any())
    assert data_sha256(export_runtime_tree(s))==data_sha256(export_runtime_tree(ref))


def test_singleton_batch_alias_independent_trace_mean():
    s=GenesisSynapse(4,4,USSynapseCfg(density=1.0));s.z_pre.fill_(.25);s.z_post.fill_(.125)
    ref=copy.deepcopy(s)
    xa,pa=ref.z_pre.unsqueeze(0).mean(0),ref.z_post.unsqueeze(0).mean(0)
    advance_time_reference(ref,1.,xa,pa,decay_weights=False,plasticity_enabled=False,spend_resource=False)
    s.advance_time(1.,s.z_pre.unsqueeze(0),s.z_post.unsqueeze(0),decay_weights=False,plasticity_enabled=False,spend_resource=False)
    assert data_sha256(export_runtime_tree(s))==data_sha256(export_runtime_tree(ref))


@pytest.mark.parametrize('batch',[1,3])
def test_frozen_resource_clock_raw_parity(batch):
    s=_syn(n=67,enable=False,full=False);ref=copy.deepcopy(s)
    gen=torch.Generator().manual_seed(557)
    for i in range(12):
        x=torch.randn(batch,67,generator=gen)*.5
        post=torch.rand(batch,67,generator=gen)
        if i%4==0:x.zero_()
        if i%4==1:x[:,::5]=2.
        opts=dict(dt=1.5,s_pre=x,s_post=post,decay_weights=False,plasticity_enabled=False,spend_resource=True)
        versions=(s.u_syn._version,ref.u_syn._version)
        advance_time_reference(ref,**opts);s.advance_time(**opts)
        assert s.u_syn._version-versions[0]==ref.u_syn._version-versions[1]
        assert torch.equal(_bits(s.u_syn),_bits(ref.u_syn))
        assert data_sha256(export_runtime_tree(s))==data_sha256(export_runtime_tree(ref))


def test_mixed_dtype_scalar_gates_clamp_finite_tensor_without_overflow():
    a=GenesisSynapse(2,2,USSynapseCfg(density=1.0));b=copy.deepcopy(a)
    x=torch.zeros(1,2)
    # Base stack incorrectly promotes both finite integers into float16 +/-inf.
    opts=dict(f_mod=torch.tensor(0.,dtype=torch.float16),
              ca_plateau_fraction=torch.tensor(10_000_000,dtype=torch.int64),
              ltd_shunt=torch.tensor(-10_000_000,dtype=torch.int64))
    u=a.learn(x,x,x,**opts)
    v=b.learn(x,x,x,f_mod=opts['f_mod'],ca_plateau_fraction=torch.tensor(1,dtype=torch.int64),ltd_shunt=torch.tensor(0,dtype=torch.int64))
    assert data_sha256(export_runtime_tree(a))==data_sha256(export_runtime_tree(b))
    assert u.w_mean==v.w_mean and u.dw_mean==v.dw_mean and torch.equal(u.ltp_mask,v.ltp_mask)
    before=data_sha256(export_runtime_tree(a))
    with pytest.raises(ValueError,match='ca_plateau_fraction must be finite'):
        a.learn(x,x,x,f_mod=torch.tensor(0.,dtype=torch.float16),ca_plateau_fraction=torch.tensor(float('nan'),dtype=torch.float64))
    assert data_sha256(export_runtime_tree(a))==before


def test_actual_resource_invalid_event_rejected_and_finite_signed_zero_keeps_bit_parity():
    s=_syn(n=64,enable=False,full=False);ref=copy.deepcopy(s)
    x=torch.zeros(2,64);x[:,0]=float('nan');x[:,1]=float('inf');x[:,2]=-.1;x[:,3]=.7
    x.view(torch.int32)[:,4]=-2147483648
    post=torch.ones(2,64)
    opts=dict(dt=1.,s_pre=x,s_post=post,decay_weights=False,plasticity_enabled=False,
              spend_resource=True,pre_active=True)
    # The Wave33 raw reference did propagate invalid bytes; demonstrate this
    # explicitly. Wave40 changes invalid admission, not valid arithmetic.
    before=data_sha256(export_runtime_tree(s))
    advance_time_reference(ref,**opts)
    assert not bool(torch.isfinite(ref.z_pre).all())
    with pytest.raises(ValueError,match="s_pre.*finite"):
        s.advance_time(**opts)
    assert data_sha256(export_runtime_tree(s))==before
    x[:,0]=0.;x[:,1]=2.
    ref=copy.deepcopy(s)
    advance_time_reference(ref,**opts);s.advance_time(**opts)
    assert torch.equal(_bits(s.u_syn),_bits(ref.u_syn))
    assert data_sha256(export_runtime_tree(s))==data_sha256(export_runtime_tree(ref))


@pytest.mark.parametrize('learn',[False,True])
def test_actual_externally_clocked_column_64_neurons_state_and_output(learn):
    col=CorticalColumn(ZoneCfg(name='SENS',g=.5,n_neurons=64,n_pv=8,n_sst=8,n_vip=4),
        64,64,USNeuronCfg(stochastic=False),USSynapseCfg(density=1.),seed=73,collect_telemetry=False)
    col.reset_state(1,device='cpu')
    for syn in (col.w_ff,col.w_fb,col.w_rec):syn.enable_scaffold=True;syn.externally_clocked=True
    ref=copy.deepcopy(col);gen=torch.Generator().manual_seed(971)
    for tick in range(1,9):
        ctx=dict(clock_tick=tick,learning_enabled=learn,a1_gain=1.,is_sleep_tick=False)
        col._mod_ctx=ctx.copy();ref._mod_ctx=ctx.copy()
        x=torch.rand(1,64,generator=gen);fb=torch.rand(1,64,generator=gen)
        with patch.object(GenesisSynapse,'advance_time',advance_time_reference), \
             patch.object(GenesisSynapse,'_decay_weight_reservoirs',_decay_weight_reservoirs_reference):
            a=ref.step(x,fb,f_mod=.5,vip_mod=.2,learn=learn)
        b=col.step(x,fb,f_mod=.5,vip_mod=.2,learn=learn)
        for k in ('s','error','l5_drive','v_s','ca','rate_d','formal_l5_drive'):
            assert torch.equal(_bits(getattr(a,k)),_bits(getattr(b,k))), k
        assert data_sha256(export_runtime_tree(col))==data_sha256(export_runtime_tree(ref))


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64])
def test_multirate_singleton_physiological_snapshot_uses_true_mean(dtype):
    from ziwago.core.multirate import MinicolumnStateHierarchy,TIER_COLD
    h=MinicolumnStateHierarchy(8,tile_size=4,warm_silence_ticks=1,cold_silence_ticks=1)
    ref=copy.deepcopy(h)
    x=torch.zeros(1,8,dtype=dtype);z=torch.full((1,8),-0.,dtype=dtype)
    for tick in (1,2):
        aff=x if tick==1 else torch.ones_like(x)
        opts=dict(g_ampa=z,g_nmda=z,g_gaba=z)
        a=h.update_tiers(tick,aff,x,z,z,**opts)
        b=ref.update_tiers(tick,aff.mean(0),x.mean(0),z.mean(0),z.mean(0),
                           g_ampa=z.mean(0),g_nmda=z.mean(0),g_gaba=z.mean(0))
        assert a==b
        assert data_sha256(export_runtime_tree(h))==data_sha256(export_runtime_tree(ref))
        if tick==1:
            assert bool((h.tile_tier==TIER_COLD).all())
            for k in ('v_sleep','adapt_sleep','g_ampa_sleep','g_nmda_sleep','g_gaba_sleep'):
                assert not bool(torch.signbit(getattr(h,k)).any())
