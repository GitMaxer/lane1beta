"""Trace-only SWR interventions. No vocabulary or training fixture required."""
import torch

from docs.archive.connectome import SpikingConnectome, make_preset
from docs.archive.connectome.probes import _clear_plastic, _restore_plastic, _snapshot_plastic


def _new():
    torch.manual_seed(7)
    return SpikingConnectome(make_preset("micro", vocab_size=64, eos_token_id=63)).eval()


@torch.no_grad()
def test_sws_teaches_synapses_without_text_and_preserves_a_detached_cortex():
    m = _new()
    x = torch.tensor([[2, 4, 9]])
    baseline = m.forward_sequence(x)[0]
    m.teach_episode_live([2, 4, 9], [19, 21], lr=.8, store_ca3=False)
    snap = _snapshot_plastic(m)
    before = m.export_checkpoint(cortex_only=True)
    no_swr = m.sleep_consolidate(None, current_ado=0)
    assert no_swr["sws_transferred_tokens"] == 0
    assert no_swr["swr_skipped_reason"] == "adenosine_below_threshold"
    _restore_plastic(m, snap)
    full = m.export_checkpoint()
    m = SpikingConnectome.from_checkpoint(full).eval()
    rep = m.sleep_consolidate(None, current_ado=.35)
    assert rep["swr_trace_count"] == 3 and rep["swr_replayed"] == 1
    assert rep["sws_delta_a"] > 0 and rep["sws_delta_b"] > 0
    assert not full["state_dict"]["plastic_b"].any()
    assert not before["state_dict"]["plastic_a"].any()
    cortical = SpikingConnectome.from_checkpoint(m.export_checkpoint(cortex_only=True)).eval()
    assert not cortical._dg_synapses and not cortical._online_token_deltas and not len(cortical.ca3)
    y = cortical.forward_sequence(x)[0]
    assert y[0, -1, 19] > baseline[0, -1, 19]
    st = cortical.init_state()
    for tid in x[0]:
        live, st, _ = cortical.step_live(tid, st)
    torch.testing.assert_close(y[:, -1], live, atol=1e-4, rtol=0)
    cortical.zones[0].pool.silence_spikes = True
    assert torch.equal(cortical.forward_sequence(x)[0], cortical.out_bias.expand_as(y))
    _clear_plastic(m)
    assert torch.equal(m.forward_sequence(x)[0], baseline)
    _restore_plastic(m, snap)
    assert not m.plastic_b.any()


@torch.no_grad()
def test_text_alone_cannot_teach_and_tagging_is_required():
    m = _new()
    m.teach_episode_live([2, 4, 9], [19], text="question", answer_text="answer", tagged=False)
    assert len(m.ca3)
    assert m.sleep_consolidate(None)["swr_skipped_reason"] == "no_tagged_dg_traces"
    assert not m.plastic_b.any()
    m._dg_synapses.clear()
    assert not m.sleep_consolidate(None)["sws_transferred_tokens"]


@torch.no_grad()
def test_fast_memory_is_per_row_and_cannot_override_silence():
    m = _new()
    x = torch.tensor([[2, 4, 9], [5, 6, 8]])
    m.teach_episode_live([2, 4, 9], [19], lr=.8)
    paired = m.forward_sequence(x)[0]
    for i, ids in enumerate(x):
        torch.testing.assert_close(m.forward_sequence(ids[None])[0][0], paired[i], rtol=0, atol=1e-4)
    m.zones[0].pool.silence_spikes = True
    assert torch.equal(m.forward_sequence(x)[0], m.out_bias.expand_as(paired))


@torch.no_grad()
def test_second_episode_preserves_existing_cortical_currents_and_reports_saturation():
    m = _new()
    m.teach_episode_live([2, 4, 9], [19, 21], lr=.8, store_ca3=False)
    m.sleep_consolidate(None)
    ids = torch.tensor([[2, 4, 9, 19, 21]])
    first = SpikingConnectome.from_checkpoint(m.export_checkpoint(cortex_only=True)).eval()
    pred = first.forward_sequence(ids)[0]
    m.teach_episode_live([1, 2, 7], [5, 6], lr=.8, store_ca3=False)
    rep = m.sleep_consolidate(None)
    assert rep["sws_trace_skips"]["already_encoded"] == 3
    after = SpikingConnectome.from_checkpoint(m.export_checkpoint(cortex_only=True)).eval()
    torch.testing.assert_close(after.forward_sequence(ids)[0], pred, rtol=0, atol=1e-4)
    tiny = SpikingConnectome(make_preset("micro", vocab_size=64, eos_token_id=63, plastic_rank=1)).eval()
    tiny.teach_episode_live([1, 2, 7], [5, 6], lr=.8)
    cap = tiny.sleep_consolidate(None)
    assert cap["sws_transferred_tokens"] == 1
    assert cap["sws_trace_skips"]["rank_full"] == 2
    old_axis = tiny.plastic_a[:, 0].clone()
    tiny.reserve_cortical_rank(3)
    resumed = SpikingConnectome.from_checkpoint(tiny.export_checkpoint()).eval()
    assert torch.equal(resumed.plastic_a[:, 0], old_axis)
    extended = resumed.sleep_consolidate(None)
    assert extended["sws_transferred_tokens"] == 2 and extended["sws_rank_after"] == 3
    assert torch.equal(resumed.plastic_a[:, 0], old_axis)


def test_generating_with_metabolism_carries_nondefault_energy_forward():
    from docs.archive.connectome import ChemModulation
    m = _new()
    c = ChemModulation(atp=.8, ado=.2)
    _, fixed = m.generate_live([1, 2, 3], max_new_tokens=0, chem=c)
    _, evolving = m.generate_live([1, 2, 3], max_new_tokens=0, chem=c, update_physiology=True)
    assert fixed["final_atp"] == .8 and fixed["final_ado"] == .2
    assert evolving["final_atp"] != fixed["final_atp"] and evolving["final_ado"] != fixed["final_ado"]


def test_paired_replay_only_changes_the_presynaptic_trace():
    single, paired = _new(), _new()
    prompt = [4, 8, 2, 1, 5, 6, 9]
    answer = [11, 12, 13, 14]
    first = single.teach_episode_live(prompt, answer, lr=.8, store_ca3=False)
    second = paired.teach_episode_live(prompt, answer, lr=.8, store_ca3=False, paired_replay=True)
    assert first["tokens_taught"] == second["tokens_taught"] == len(answer) + 1
    assert second["peer_ticks"] == len(prompt) + len(answer) + 1
    assert len(second["paired_cosines"]) == second["tokens_taught"]
    for one, two in zip(single._dg_synapses, paired._dg_synapses, strict=True):
        assert one["weights"] == two["weights"]
        assert torch.equal(one["key"], two["key"])
        torch.testing.assert_close(two["cortical_trace"].norm(), torch.tensor(1.0))
    for key, value in single._online_token_deltas.items():
        assert torch.equal(value, paired._online_token_deltas[key])
    assert min(second["paired_cosines"]) < .999
    assert paired.sleep_consolidate(None)["sws_transferred_tokens"] > 0
