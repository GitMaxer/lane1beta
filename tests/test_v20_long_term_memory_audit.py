import torch

from ziwago.config import USSynapseCfg
from ziwago.core.synapse import (
    GenesisSynapse,
    SCAFFOLD_HARD,
    SCAFFOLD_PLASTIC,
    SCAFFOLD_SOFT,
)
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from ziwago.scco.episodic_responsibility import EpisodeLedger, fast_snapshot
from ziwago.scco.replay_qualification import preview_capture, qualified_capture


def make_synapse(n_pre=3, n_post=2):
    syn = GenesisSynapse(n_pre, n_post,
                         USSynapseCfg(density=1.0, sign="exc"), seed=31)
    syn.w_slow.fill_(0.3)
    syn.w_fast.fill_(0.2)
    syn.tag.fill_(0.8)
    return syn


def test_silent_legacy_decay_obeys_scaffold_and_pin_masks():
    syn = make_synapse()
    syn.enable_scaffold = True
    syn.pinned_block_mask = torch.zeros_like(syn.mask)
    syn.scaffold_state.fill_(SCAFFOLD_PLASTIC)
    syn.scaffold_state[0, 1] = SCAFFOLD_SOFT
    syn.scaffold_state[0, 2] = SCAFFOLD_HARD
    syn.pinned_block_mask[1, 0] = True
    before_fast = syn.w_fast.clone()
    before_slow = syn.w_slow.clone()

    syn.learn(torch.zeros(1, 2), torch.zeros(1, 3), torch.zeros(1, 2),
              1.0, dt=2.0)

    torch.testing.assert_close(
        syn.w_fast[0, 0], before_fast[0, 0] * (0.9995 ** 2), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        syn.w_slow[0, 0], before_slow[0, 0] * (syn.cfg.decay ** 2),
        rtol=1e-6, atol=1e-7)
    for row, col in ((0, 1), (0, 2), (1, 0)):
        assert syn.w_fast[row, col] == before_fast[row, col]
        assert syn.w_slow[row, col] == before_slow[row, col]


def test_qualified_capture_respects_hard_pinned_and_read_only_contracts():
    syn = make_synapse()
    syn.enable_scaffold = True
    syn.pinned_block_mask = torch.zeros_like(syn.mask)
    syn.scaffold_state.fill_(SCAFFOLD_HARD)
    syn.pinned_block_mask.zero_()
    syn.pinned_block_mask[0, 0] = True
    before = tuple(value.clone() for value in (syn.w_slow, syn.w_fast, syn.tag))

    assert preview_capture(syn, torch.ones(3), 0.5) == (0, 0.0)
    assert qualified_capture(syn, torch.ones(3), 0.5)["matching_synapses"] == 0
    for old, current in zip(before, (syn.w_slow, syn.w_fast, syn.tag)):
        assert torch.equal(old, current)

    syn.scaffold_state.fill_(SCAFFOLD_PLASTIC)
    syn.learning_enabled = False
    before = tuple(value.clone() for value in (syn.w_slow, syn.w_fast, syn.tag))
    assert preview_capture(syn, torch.ones(3), 0.5) == (0, 0.0)
    assert qualified_capture(syn, torch.ones(3), 0.5)["matching_synapses"] == 0
    for old, current in zip(before, (syn.w_slow, syn.w_fast, syn.tag)):
        assert torch.equal(old, current)


def test_native_tag_capture_consumes_only_realized_requested_transfer():
    syn = make_synapse()
    high = syn._slow_weight_bounds()[1]
    syn.w_slow[:, 0] = high
    syn.w_fast[0, 0] = 0.2
    syn.tag[0, 0] = 0.8
    before_tag = syn.tag[0, 0].clone()
    no_op = syn.consolidate_tagged(torch.tensor([1.0, 0.0, 0.0]),
                                   factor=0.1, return_stats=True)
    assert no_op["matching_synapses"] == 0
    assert syn.tag[0, 0] == before_tag

    syn.enable_scaffold = True
    syn.scaffold_state[0, 1] = SCAFFOLD_SOFT
    syn.tag[:, 1] = 0.0
    syn.w_slow[0, 1] = high - 0.01
    syn.w_fast[0, 1] = 0.4
    syn.tag[0, 1] = 0.8
    partial = syn.consolidate_tagged(torch.tensor([0.0, 1.0, 0.0]),
                                    factor=0.1, return_stats=True)
    assert partial["matching_synapses"] == 1
    assert abs(partial["applied_transfer_l1"] - 0.01) < 1e-6
    # 0.01 of the requested 0.04 transfer fit in slow memory; preserve the
    # remaining 75% of this tag so the untransferred portion is not forgotten.
    assert abs(float(syn.tag[0, 1]) - 0.6) < 1e-5
    assert syn.replay_captures[0, 1] == 1
    assert abs(float(syn.pnn_maturity[0, 1]) - 0.14) < 1e-6


def test_sws_capture_counter_requires_replay_cue_and_applied_transfer():
    syn = make_synapse()
    syn.enable_scaffold = True
    syn.scaffold_state.fill_(SCAFFOLD_PLASTIC)
    syn.si_omega.zero_()
    syn.si_importance.zero_()
    syn.consolidate(factor=0.5, replay_x=None, return_stats=True)
    assert int(syn.replay_captures.sum()) == 0
    assert torch.count_nonzero(syn.pnn_maturity) == 0

    replay = make_synapse()
    replay.enable_scaffold = True
    replay.scaffold_state.fill_(SCAFFOLD_PLASTIC)
    replay.si_omega.zero_()
    replay.si_importance.zero_()
    result = replay.consolidate(factor=0.5, replay_x=torch.ones(3),
                                return_stats=True)
    assert result["transferred_synapses"] == int((replay.w_slow != 0.3 * 0.995).sum())
    assert int(replay.replay_captures.sum()) > 0
    assert float(replay.pnn_maturity.max()) > 0.0

    unchanged = tuple(x.clone() for x in (replay.w_slow, replay.w_fast,
                                          replay.replay_captures, replay.pnn_maturity))
    try:
        replay.consolidate(factor=0.5, replay_x=torch.ones(4), return_stats=True)
    except ValueError:
        pass
    else:
        raise AssertionError("malformed replay cue must be rejected")
    for before, after in zip(unchanged, (replay.w_slow, replay.w_fast,
                                        replay.replay_captures, replay.pnn_maturity)):
        assert torch.equal(before, after)


def test_saturated_consolidation_reports_applied_not_requested_edges():
    syn = make_synapse()
    syn.enable_scaffold = True
    syn.scaffold_state.fill_(SCAFFOLD_SOFT)
    syn.w_slow.fill_(syn._slow_weight_bounds()[1])
    syn.w_fast.fill_(0.2)
    stats = syn.consolidate(factor=1.0, return_stats=True)
    assert stats["requested_transfer_l1"] > 0.0
    assert stats["applied_transfer_l1"] == 0.0
    assert stats["transferred_synapses"] == 0


def test_chabc_rejects_bad_mask_without_side_effect_and_excludes_pins():
    syn = make_synapse()
    syn.enable_scaffold = False
    syn.pinned_block_mask = torch.zeros_like(syn.mask)
    syn.chabc_window_ticks = 0
    syn.scaffold_state.fill_(SCAFFOLD_HARD)
    try:
        syn.trigger_chabc_event(torch.ones(1))
    except ValueError:
        pass
    else:
        raise AssertionError("bad post mask must be rejected")
    assert syn.enable_scaffold is False
    assert syn.chabc_window_ticks == 0
    assert torch.all(syn.scaffold_state == SCAFFOLD_HARD)
    try:
        syn.trigger_chabc_event(None, window_ticks=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative ChABC duration must be rejected")
    assert syn.enable_scaffold is False
    assert syn.chabc_window_ticks == 0

    syn.pinned_block_mask.zero_()
    syn.pinned_block_mask[0, 0] = True
    unlocked = syn.trigger_chabc_event(torch.ones(2))
    assert unlocked == syn.mask.numel() - 1
    assert syn.scaffold_state[0, 0] == SCAFFOLD_HARD


def test_zero_structural_budget_forbids_pruning_and_sprouting():
    syn = GenesisSynapse(2, 2, USSynapseCfg(density=1.0, sign="exc"), seed=33)
    syn.mask[0, 0] = False
    syn.w_slow.zero_()
    syn.w_fast.zero_()
    syn.tag.zero_()
    syn.spine_age.fill_(21.0)
    syn.spine_health.fill_(0.1)
    before = syn.mask.clone()

    result = syn.structural_plasticity(
        prune_thresh=1.0, max_frac=0.0, error_level=1.0, bdnf=1.0,
        allow_pruning=True, allow_sprouting=True)

    assert result == (0, 0)
    assert torch.equal(syn.mask, before)


def test_episode_ledger_does_not_capture_hard_or_read_only_weights():
    for mode in ("hard", "read_only"):
        syn = make_synapse()
        syn.w_fast.zero_()
        ledger = EpisodeLedger()
        before = fast_snapshot([syn])
        syn.w_fast[0, 0] = 0.2
        syn.tag[0, 0] = 1.0
        ledger.record(0, 0, 1.0, before, [syn])
        if mode == "hard":
            syn.enable_scaffold = True
            syn.scaffold_state[0, 0] = SCAFFOLD_HARD
        else:
            syn.learning_enabled = False
        old_slow = syn.w_slow.clone()
        old_fast = syn.w_fast.clone()
        result = ledger.capture(0, [syn], [torch.ones(3)], factor=0.5)
        assert result["transfers"] == 0
        assert torch.equal(old_slow, syn.w_slow)
        assert torch.equal(old_fast, syn.w_fast)
        assert ledger.mass(0) > 0.0


def test_mesh_pruning_clears_eligibility_and_learning_cannot_recreate_edges():
    mesh = CorticalSynapticMesh(1, 4, seed=3, connections_per_source=2)
    mesh.zone_connection_weights.fill_(0.5)
    mesh.zone_connection_weights[0, 0] = torch.tensor([0.99, 0.01])
    mesh.recurrent_connection_weights.fill_(0.5)
    mesh.recurrent_connection_weights[0] = torch.tensor([0.99, 0.01])
    mesh.eligibility.fill_(1.0)
    mesh.recurrent_eligibility.fill_(1.0)
    mesh.consolidate_sws(factor=0.0, relative_prune_threshold=0.08)
    assert mesh.zone_connection_weights[0, 0, 1] == 0.0
    assert mesh.recurrent_connection_weights[0, 1] == 0.0
    assert mesh.eligibility[0, 0, 1] == 0.0
    assert mesh.recurrent_eligibility[0, 1] == 0.0

    # A previously captured credit can still arrive after pruning, but it may
    # update only currently occupied slots. Empty rows stay empty as well.
    mesh.eligibility[0, 0, 1] = 10.0
    mesh.recurrent_eligibility[0, 1] = 10.0
    mesh.zone_connection_weights[0, 1].zero_()
    mesh.recurrent_connection_weights[1].zero_()
    mesh.learn(torch.ones(4))
    assert mesh.zone_connection_weights[0, 0, 1] == 0.0
    assert mesh.recurrent_connection_weights[0, 1] == 0.0
    assert torch.count_nonzero(mesh.zone_connection_weights[0, 1]) == 0
    assert torch.count_nonzero(mesh.recurrent_connection_weights[1]) == 0


def test_rem_zonal_sprout_uses_mesh_targets_and_resets_reused_slot_trace():
    mesh = CorticalSynapticMesh(1, 4, seed=4, connections_per_source=2)
    mesh.zone_targets[0, 0] = torch.tensor([0, 2])
    mesh.zone_targets[0, 1] = torch.tensor([2, 3])
    mesh.zone_connection_weights.zero_()
    mesh.zone_connection_weights[0, 0] = torch.tensor([0.5, 0.0])
    mesh.zone_connection_weights[0, 1] = torch.tensor([0.5, 0.5])
    mesh.eligibility[0, 0, 1] = 9.0
    old = torch.tensor([1.0, 0.0, 0.0, 0.0])
    fresh = torch.tensor([0.0, 1.0, 0.0, 0.0])

    stats = mesh.sprout_from_episode_traces({0: old}, {0: fresh}, max_new_edges=1)

    assert stats["zonal_edges_created"] == 1
    assert stats["recurrent_edges_created"] == 0
    assert mesh.zone_targets[0, 0, 1] == 2
    assert mesh.zone_connection_weights[0, 0, 1] > 0.0
    assert mesh.eligibility[0, 0, 1] == 0.0


def test_ordinary_mesh_learning_preserves_an_all_zero_row():
    mesh = CorticalSynapticMesh(1, 4, seed=5, connections_per_source=2)
    mesh.zone_connection_weights[0, 2].zero_()
    mesh.recurrent_connection_weights[2].zero_()
    mesh.learn(torch.ones(4))
    assert torch.count_nonzero(mesh.zone_connection_weights[0, 2]) == 0
    assert torch.count_nonzero(mesh.recurrent_connection_weights[2]) == 0
