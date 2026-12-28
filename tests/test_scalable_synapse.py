from __future__ import annotations

import pytest

import math

import torch

from ziwago.core.synapse import GenesisSynapse, USSynapseCfg


def test_sparseprop_diagnostics_match_the_first_64_active_drives():
    import heapq
    syn = GenesisSynapse(16, 96, USSynapseCfg(density=1.), seed=31,
                         collect_telemetry=True)
    output = syn.drive_pdsr(torch.ones(1,16))
    expected = []
    for i, value in enumerate(output.abs().mean(0)):
        if value > 1e-7 and len(expected)<64:
            heapq.heappush(expected,(-float(value),i))
    assert syn.sparseprop_heap==expected and len(expected)==64


def test_external_clock_advance_time_decays_traces_and_recovers_resource():
    syn = GenesisSynapse(2, 1, USSynapseCfg(), seed=3)
    syn.externally_clocked = True
    syn.z_pre[:] = torch.tensor([2.0, 4.0])
    syn.z_post[:] = torch.tensor([3.0])
    syn.eligibility[:] = 0.8
    syn.tag[:] = 0.6
    syn.u_syn[:] = 0.4
    syn.w_slow[:] = 0.2
    syn.w_fast[:] = 0.1
    syn.spine_age.zero_()
    syn.spine_health[:] = 0.5

    dt = 2.0
    syn.advance_time(dt, s_pre=torch.zeros(2), s_post=torch.zeros(1))

    assert torch.allclose(syn.z_pre, torch.tensor([2.0, 4.0]) * math.exp(-dt / syn.cfg.tau_x))
    assert torch.allclose(syn.z_post, torch.tensor([3.0]) * math.exp(-dt / syn.cfg.tau_x))
    assert torch.allclose(syn.eligibility, torch.full((1, 2), 0.8 * math.exp(-dt / 1000.0)))
    assert torch.allclose(syn.tag, torch.full((1, 2), 0.6 * math.exp(-dt / 2000.0)))
    assert torch.allclose(syn.w_slow, torch.full((1, 2), 0.2 * syn.cfg.decay**dt))
    assert torch.allclose(syn.w_fast, torch.full((1, 2), 0.1 * 0.9995**dt))
    recovery = 1.0 - math.exp(-dt / 500.0)
    assert torch.allclose(syn.u_syn, torch.full((1, 2), 0.4 + (1.0 - 0.4) * recovery))
    assert torch.equal(syn.spine_age, torch.ones((1, 2)) * dt * syn.mask.float())
    assert torch.allclose(syn.spine_health, torch.full((1, 2), 0.5 * math.exp(dt * math.log(0.998))))


def test_drive_zero_input_stays_zero_with_nonzero_synaptic_state():
    syn = GenesisSynapse(3, 2, USSynapseCfg(), seed=7)
    syn.u_syn.fill_(0.7)
    syn.w_slow.fill_(0.4)
    syn.w_fast.fill_(0.2)
    syn.stp_gain = 1.3
    assert torch.count_nonzero(syn.drive(torch.zeros(3))) == 0


def test_cooperation_matches_dense_kernel_after_changes_and_reload():
    torch.set_num_threads(1)
    for pre,post in [(257,32),(1024,1024)]:
        syn=GenesisSynapse(pre,post,USSynapseCfg())
        x=torch.rand(post,pre)
        expected = syn.branch_kernel.clone()
        torch.testing.assert_close(syn._cooperative_drive(x),x@expected,rtol=1e-6,atol=1e-7)
        # A diagnostic snapshot must not alter shared native geometry.
        diagnostic = syn.branch_kernel
        diagnostic[0,-1] = .9
        assert torch.equal(syn.branch_kernel,expected)
        torch.testing.assert_close(syn._cooperative_drive(x),x@expected,rtol=1e-6,atol=1e-7)
        # Legacy exact geometry is admitted, altered geometry is rejected.
        syn.branch_kernel=expected.clone()
        with pytest.raises(ValueError,match="legacy branch_kernel differs"):
            syn.branch_kernel=torch.zeros_like(expected)
        torch.testing.assert_close(syn._cooperative_drive(x),x@expected,rtol=1e-6,atol=1e-7)
