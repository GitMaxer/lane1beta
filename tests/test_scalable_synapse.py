from __future__ import annotations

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


def test_legacy_silent_learning_tick_decays_credit_and_activity_traces():
    syn = GenesisSynapse(2, 1, USSynapseCfg(), seed=3)
    syn.eligibility.fill_(0.8)
    syn.r_err.fill_(0.6)
    syn.r_pre.fill_(0.4)
    syn.z_pre.fill_(1e-7)
    syn.z_post.fill_(0.7)
    zeros_pre = torch.zeros(1, 2)
    zeros_post = torch.zeros(1, 1)

    syn.learn(zeros_post, zeros_pre, zeros_post, f_mod=1.0, dt=1000.0)

    torch.testing.assert_close(
        syn.eligibility, torch.full_like(syn.eligibility, 0.8 * math.exp(-1.0)))
    torch.testing.assert_close(
        syn.r_err, torch.full_like(syn.r_err, 0.6 * math.exp(-2.0)))
    torch.testing.assert_close(
        syn.r_pre, torch.full_like(syn.r_pre, 0.4 * math.exp(-2.0)))
    torch.testing.assert_close(
        syn.z_pre, torch.full_like(syn.z_pre, 1e-7 * math.exp(-1000.0 / syn.cfg.tau_x)))
    torch.testing.assert_close(
        syn.z_post, torch.full_like(syn.z_post, 0.7 * math.exp(-1000.0 / syn.cfg.tau_x)))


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
        for i in range(3):
            if i==1:
                syn.branch_kernel[0,-1]=.9
            if i==2:
                syn.branch_kernel=torch.zeros_like(syn.branch_kernel)
            torch.testing.assert_close(syn._cooperative_drive(x),x@syn.branch_kernel,rtol=1e-6,atol=1e-7)
