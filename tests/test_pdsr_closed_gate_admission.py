"""Actual PDSR closed-sample overflow, exact finite controls and native parity."""
from unittest.mock import patch
import random

import numpy as np
import pytest
import torch

from ziwago.core import synapse as synmod
from ziwago.core.synapse import GenesisSynapse, USSynapseCfg, _apply_pdsr_post_gate
from ziwago.cortex.column import _column_drive
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def _legacy_mask(drive,gate):
    return drive * gate.to(drive.dtype)


def _digest(obj):
    return data_sha256(export_runtime_tree(obj))


def _projection_fixture(telemetry, npost, case, dtype=torch.float32, device="cpu"):
    owner=GenesisSynapse(8,npost,USSynapseCfg(density=1.),seed=123,
                        collect_telemetry=telemetry)
    owner.enable_block_sparse=True
    owner.block_size=4
    owner.mask.fill_(True)
    owner.w_slow.zero_()
    owner.w_fast.zero_()
    owner.u_syn.fill_(1.)
    owner.stp_gain=1.
    # Both samples share GEMM. Different rows are open per sample. If a
    # partial global output union exists (npost12), the third tile is closed in
    # both samples and telemetry selects the index_copy branch.
    owner.w_slow[:4,0]=1e-38 if case in ("overflow","all_closed","open_overflow") else 1.
    owner.w_slow[4:8,0]=-2.
    if npost>8:
        owner.w_slow[8:,0]=-2.
    x=torch.zeros(2,8,dtype=dtype,device=device)
    x[:,0]=3e38 if case in ("overflow","all_closed","open_overflow") else 1.
    if case in ("overflow","all_closed","open_overflow"):
        x[1,0]=1.
    hint=torch.full((2,npost),-1.,dtype=dtype,device=device)
    hint[0,:4]=0.
    hint[1,4:8]=0.
    if case=="all_closed":
        hint[1,:]=-1.
    if case=="open_overflow":
        hint[0,4:8]=0.
    if device!="cpu":
        # Match existing native synapse test fixture migration. The module
        # itself does not own a .to method; move only its tensor fields before
        # the first clock/use, preserving integer/bool dtypes.
        for key,value in vars(owner).copy().items():
            if isinstance(value,torch.Tensor):
                setattr(owner,key,value.to(device=device))
    return owner,x,hint


def _project(telemetry,npost,case,legacy=False,device="cpu"):
    owner,x,hint=_projection_fixture(telemetry,npost,case,device=device)
    if legacy:
        with patch.object(synmod,"_apply_pdsr_post_gate",_legacy_mask):
            out,gates=_column_drive(owner,x,hint)
    else:
        out,gates=_column_drive(owner,x,hint)
    return out,gates,owner


@pytest.mark.parametrize("telemetry",[False,True])
@pytest.mark.parametrize("npost",[8,12])
def test_actual_closed_sample_finite_inputs_overflow_only_legacy(telemetry,npost):
    old,g0,_=_project(telemetry,npost,"overflow",True)
    new,g1,_=_project(telemetry,npost,"overflow")
    op=g0[1]
    assert _digest(g0)==_digest(g1)
    assert (~torch.isfinite(old[~op])).any()
    assert torch.isfinite(old[op]).all()
    assert torch.isfinite(new[~op]).all() and (new[~op]==0).all()
    assert torch.equal(new[op].view(torch.int32),old[op].view(torch.int32))


@pytest.mark.parametrize("telemetry",[False,True])
@pytest.mark.parametrize("npost",[8,12])
def test_actual_ordinary_finite_signed_zeros_output_and_owner_exact(telemetry,npost):
    old,g0,o0=_project(telemetry,npost,"finite",True)
    new,g1,o1=_project(telemetry,npost,"finite")
    assert _digest(g0)==_digest(g1)
    assert torch.equal(new.view(torch.int32),old.view(torch.int32))
    assert _digest(o0)==_digest(o1)
    assert (torch.signbit(new[~g1[1]]) & (new[~g1[1]]==0)).any()


@pytest.mark.parametrize("telemetry",[False,True])
def test_open_exceptional_value_remains_and_all_closed_is_zero(telemetry):
    old,g0,_=_project(telemetry,8,"open_overflow",True)
    new,g1,_=_project(telemetry,8,"open_overflow")
    assert _digest(g0)==_digest(g1)
    assert torch.isinf(new[g1[1]]).any()
    assert torch.equal(new[g1[1]].view(torch.int32),old[g0[1]].view(torch.int32))
    closed,gc,_=_project(telemetry,8,"all_closed")
    assert not gc[1][1].any()
    assert torch.isfinite(closed[~gc[1]]).all()
    assert (closed[~gc[1]]==0).all()


@pytest.mark.parametrize("dtype,bits",[(torch.float16,torch.int16),
                                      (torch.bfloat16,torch.int16),
                                      (torch.float32,torch.int32),
                                      (torch.float64,torch.int64)])
def test_pointwise_admission_preserves_finite_bits_and_open_exceptional_bits(dtype,bits):
    x=torch.tensor([0.,-0.,1.,-1.,float("inf"),float("-inf"),float("nan"),float("nan")],dtype=dtype)
    g=torch.tensor([False,False,True,False,True,False,False,True])
    out=_apply_pdsr_post_gate(x,g)
    base=_legacy_mask(x,g)
    ordinary=torch.isfinite(x)
    assert torch.equal(out[ordinary].view(bits),base[ordinary].view(bits))
    assert torch.equal(out[g].view(bits),x[g].view(bits))
    assert torch.isfinite(out[~g]).all()


def test_finite_autograd_matches_original_gate_derivative():
    x=torch.tensor([1.,-2.,3.,-4.],requires_grad=True)
    gate=torch.tensor([True,False,False,True])
    old=_legacy_mask(x,gate)
    g0=torch.autograd.grad(old.sum(),x)[0]
    new=_apply_pdsr_post_gate(x,gate)
    g1=torch.autograd.grad(new.sum(),x)[0]
    assert torch.equal(g0,g1) and torch.equal(g1,gate.float())


@pytest.mark.parametrize("seed",[11,314])
def test_actual_integrated_ordinary_ticks_full_state_and_output_exact(seed):
    from test_scco_integration import reduced
    traces=[]
    for legacy in (True,False):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        owner=reduced(seed=seed,zones=3,width=64)
        owner.learning_enabled=True
        owner.life.training_active=False
        g=torch.Generator().manual_seed(seed+500)
        rows=[]
        from contextlib import nullcontext
        ctrl=patch.object(synmod,"_apply_pdsr_post_gate",_legacy_mask) if legacy else nullcontext()
        with ctrl:
            for i in range(12):
                if i==4:
                    owner.life.training_active=True
                if i==8:
                    owner.chemistry.request_sleep()
                for col in owner.moe_cortex.columns:
                    col.pyr.v_a[...,:16].fill_(col.pyr.cfg.e_l-10.)
                out=owner.life.tick(owner,torch.rand(64,generator=g),
                                    route_lock_ids=[i%3,(i+1)%3])
                rows.append((owner.chemistry.tick,
                             data_sha256(owner.export_runtime_state()),_digest(out)))
        traces.append(rows)
    assert traces[0]==traces[1] and len(traces[0])==12


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
@pytest.mark.parametrize("telemetry",[False,True])
def test_cuda_native_projection_gate(telemetry):
    old,g0,_=_project(telemetry,8,"overflow",True,device="cuda")
    new,g1,_=_project(telemetry,8,"overflow",device="cuda")
    assert torch.equal(g0[1],g1[1]) and torch.isfinite(new[~g1[1]]).all()
    assert torch.equal(new[g1[1]].view(torch.int32),old[g0[1]].view(torch.int32))
