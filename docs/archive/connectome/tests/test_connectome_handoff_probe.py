"""Bounded real-spike handoff regression; no external model or dataset."""
from docs.archive.connectome.tools.connectome_handoff_probe import run


def test_first_tick_and_all_zones_after_serialized_external_training():
    report = run(seed=17, steps=4)
    assert report['exact_state_dict_after_import']
    assert report['train_positions'] == 128
    fixed = report['after_import']['controls']['matched_fixed']
    assert fixed['first_tick_pass'] and fixed['all_ticks_pass']
    assert report['assimilation']['x_ticks'] == 0
    assert len(fixed['zones']) == 4
    assert all(z['spike_mismatches'] == 0 for z in fixed['zones'].values())
    assert report['after_import']['controls']['reset_every_token']['positions'] == 16
    assert report['post_handoff_learning']['tokens_attempted'] == 2
    # Do NOT assert unrelated retention or local learning gain merely because
    # weights imported; these are measured and reported independently.
    assert 'unrelated_nll_delta' in report['post_handoff_learning']
