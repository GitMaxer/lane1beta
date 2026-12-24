from __future__ import annotations

import math

import torch

from ziwago.core.synapse import GenesisSynapse, USSynapseCfg


def _check_case(x: torch.Tensor, gate_hint: torch.Tensor | None) -> None:
    # Odd dimensions exercise padding in both block dimensions.
    syn = GenesisSynapse(7, 9, USSynapseCfg(density=0.55), seed=19,
                         collect_telemetry=True)
    syn.block_size = 4
    syn.enable_block_sparse = True
    # Hand-set a reproducible mask with active and inactive connections.
    syn.mask.copy_(((torch.arange(63).reshape(9, 7) * 7 + 3) % 11) < 6)
    syn.w_slow.copy_(torch.arange(63, dtype=torch.float32).reshape(9, 7) / 100)
    syn.w_fast.zero_()

    output, (pre_gate, post_gate) = syn.drive_pdsr(
        x, apical_subspace_hint=gate_hint, return_transmission_gate=True)
    x2 = x.unsqueeze(0) if x.ndim == 1 else x
    pre = x2.abs() > 1e-6
    if gate_hint is None:
        post = torch.ones((x2.shape[0], 9), dtype=torch.bool)
    else:
        hint = gate_hint.unsqueeze(0) if gate_hint.ndim == 1 else gate_hint
        if hint.shape[0] == 1 and x2.shape[0] > 1:
            hint = hint.expand(x2.shape[0], -1)
        blocks = math.ceil(9 / 4)
        padded = torch.full((hint.shape[0], blocks * 4), float("-inf"))
        padded[:, :9] = hint
        post = ((padded.reshape(hint.shape[0], blocks, 4).amax(2) >= -0.25)
                | torch.isnan(padded.reshape(hint.shape[0], blocks, 4).amax(2)))
        post = post.repeat_interleave(4, dim=1)[:, :9]

    active_pre = pre.any(0)
    open_post = post.any(0)
    expected = torch.zeros((x2.shape[0], 9))
    rows = torch.where(open_post)[0]
    cols = torch.where(active_pre)[0]
    if rows.numel() and cols.numel():
        expected[:, rows] = (x2[:, cols] @ syn.w[rows][:, cols].t()) * post[:, rows]
    if x.ndim == 1:
        expected = expected.squeeze(0)
    assert torch.allclose(output, expected)
    assert torch.equal(pre_gate, pre)
    assert torch.equal(post_gate, post if pre.any() else torch.zeros_like(post))
    # A globally silent input takes the documented fast path before the
    # post-gate reductions; it returns closed-by-input zero output and resets
    # per-call row counters to zero (the hint itself is not a driven sample).
    silent = not bool(pre.any())
    assert syn.last_pdsr_open_rows == (0 if silent else int(open_post.sum()))
    assert syn.last_pdsr_all_closed_samples == (0 if silent else int((~post.any(1)).sum()))

    n_post_blocks, n_pre_blocks = math.ceil(9 / 4), math.ceil(7 / 4)
    padded_mask = torch.zeros((n_post_blocks * 4, n_pre_blocks * 4), dtype=torch.bool)
    padded_mask[:9, :7] = syn.mask & open_post[:, None] & active_pre[None, :]
    block_any = padded_mask.reshape(n_post_blocks, 4, n_pre_blocks, 4).permute(0, 2, 1, 3).any((2, 3))
    expected_empty = round(float((~block_any).sum()) / (n_post_blocks * n_pre_blocks), 4)
    useful = int((syn.mask & open_post[:, None] & active_pre[None, :]).sum())
    if not silent:
        assert syn.last_block_emptiness_ratio == expected_empty
        assert syn.cum_useful_macs == float(useful)


def test_pdsr_projection_gates_and_telemetry_include_padding_and_silence():
    x = torch.tensor([[1., 0., 0., 0., 0., 0., 0.],
                      [0., 0., 0., 0., 0., 2., 0.]])
    hint = torch.tensor([[-1., -1., 0., 0., -1., -1., -1., -1., -1.],
                         [-1., -1., -1., -1., -1., -1., -1., -1., -1.]])
    _check_case(x, hint)
    _check_case(torch.zeros_like(x), hint)
    _check_case(torch.tensor([0., 0., 0., 0., 0., 1., 0.]), None)


def test_pdsr_mixed_dense_and_sparse_batch_rows_keep_individual_gates():
    x = torch.tensor([[1., 1., 1., 1., 1., 1., 1.],
                      [0., 0., 0., 0., 0., 1., 0.]])
    hint = torch.tensor([[-1., -1., -1., -1., -1., -1., -1., -1., -1.],
                         [-1., -1., -1., -1., 0., -1., -1., -1., -1.]])
    _check_case(x, hint)
