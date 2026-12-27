"""Read-only lexical fallback contract on real tiny Flat/CA3 owners."""
from unittest.mock import patch

import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.organism.trainer_handoff import data_sha256


# An explicit byte-fragment/short-token fixture; real GPT-2 BPE is exercised
# separately by the public-asset probe, not substituted with these fixtures.
LEXICON = {0: ' The', 1: ' lantern', 2: ' is', 3: ' red', 4: ' and',
           5: ' the', 6: ' cup', 7: ' blue', 8: '.', 9: ' not', 10: ' bright',
           11: ' Ed', 12: ' Jo', 13: ' belongs', 14: ' to', 15: '?',
           16: '!', 17: ' ', 18: 'Ã', 19: '©'}


def _core():
    core = tiny_core()
    core._id_to_token_raw.update(LEXICON)
    core._decoded_token_cache = {}
    def encode(text):
        # Preserve these explicit token identities; the last pair stands for
        # a split UTF-8 code point rather than individually meaningful text.
        import re
        words = re.findall(r"[A-Za-z]+|[.?!]|é", text)
        reverse = {value.strip(): key for key, value in LEXICON.items()}
        return [tid for word in words for tid in ((18, 19) if word == 'é' else
                                                  (reverse[word],))]
    core.encode_text = encode
    return core


def _digest(core):
    return data_sha256(core.export_runtime_state(reuse_tensors=True, versions={}))


@pytest.mark.parametrize('left,right', [
    ('The lantern is red and the cup is blue.', 'The lantern is blue and the cup is red.'),
    ('The lantern is bright.', 'The lantern is not bright.'),
    ('The lantern belongs to Ed.', 'The lantern belongs to Jo.'),
    ('The lantern belongs to Ed.', 'The lantern belongs to Ed?'),
    ('The lantern belongs to Ed.', 'The lantern belongs to é.'),
])
def test_fresh_fallback_preserves_raw_ids_but_legacy_sdr_address(left, right):
    core = _core()
    readout = core.dendritic_plateau_readout
    before = _digest(core)
    results = {}
    for aware in (False, True):
        rows = []
        for prompt in (left, right):
            with core.evaluation_context():
                orig_stim = core.compute_stimulus_vec64
                orig_sdr = readout._compute_cortical_sdr2048
                with patch.object(core, 'compute_stimulus_vec64', wraps=orig_stim) as stim, \
                        patch.object(readout, '_compute_cortical_sdr2048', wraps=orig_sdr) as sdr:
                    pole, = core.compute_clause_attractor_poles(prompt, loss_aware_fallback=aware)
                    rows.append((tuple(stim.call_args.args[0]), tuple(sdr.call_args.args[0]), pole.clone()))
                assert readout.last_top_pole_idx == -1 and readout.last_ca3_no_match
                assert not core.last_selected_ca3_pole_indices
            assert _digest(core) == before
        results[aware] = rows
    assert results[False][0][0] == results[False][1][0]
    for i, prompt in enumerate((left, right)):
        assert results[True][i][0] == tuple(core.encode_text(prompt))
        assert results[True][i][1] == results[False][i][1]  # historical lookup unchanged
    assert torch.equal(results[False][0][2], results[False][1][2])
    assert not torch.equal(results[True][0][2], results[True][1][2])


def test_recall_from_legacy_address_exact_in_both_modes():
    core = _core(); readout = core.dendritic_plateau_readout
    prompt = 'The lantern is bright.'
    old_address = core.clause_content_ids(core.encode_text(prompt))
    cue = core.compute_stimulus_vec64(old_address)
    row = ReadoutBanks._imprint_ca3_pole(readout, cue, old_address, [10], 1.5)
    assert row == 0
    before = _digest(core)
    recalled = []
    for mode in ('native','loss_aware'):
        with core.evaluation_context():
            raw = core.compute_stimulus_vec64(core.encode_text(prompt))
            q,poles,_ = core._prepare_language_query(prompt, raw, fast=True, query_preparation_mode=mode)
            assert core.last_selected_ca3_pole_indices == [0]
            recalled.append((q.clone(),poles[0].clone(),core.chemistry.tick))
        assert _digest(core) == before
    assert torch.equal(recalled[0][0],recalled[1][0])
    assert torch.equal(recalled[0][1],recalled[1][1])
    assert recalled[0][2] == recalled[1][2]


def test_loss_aware_mode_rejects_live_generation_and_training_before_writes():
    core = _core(); before = _digest(core)
    with pytest.raises(ValueError,match='evaluation_context'):
        core.pure_neural_generate_response('The lantern is bright.',query_preparation_mode='loss_aware')
    with pytest.raises(ValueError,match='evaluation_context'):
        core.compute_clause_attractor_poles('The lantern is bright.',loss_aware_fallback=True)
    with pytest.raises(TypeError,match='bool'):
        core.compute_clause_attractor_poles('The lantern is bright.',loss_aware_fallback=1)
    with pytest.raises(ValueError,match='not a training mode'):
        core.train_wave_with_neuromodulator_reward([],query_preparation_mode='loss_aware')
    assert _digest(core) == before


def test_nonempty_bank_rejection_does_not_retry_new_sdr_or_claim_recall():
    core = _core(); readout = core.dendritic_plateau_readout
    prompt = 'The lantern is not bright.'
    old_address = core.clause_content_ids(core.encode_text(prompt))
    # Synthetic controlled historical row with opposite cue and the same
    # SDR support. The real scorer suppresses sdr_drive under negative cosine.
    old_cue = core.compute_stimulus_vec64(old_address)
    ReadoutBanks._imprint_ca3_pole(readout, -old_cue, old_address, [10], 1.5)
    before = _digest(core)
    for aware in (False, True):
        with core.evaluation_context():
            with patch.object(readout, '_compute_cortical_sdr2048',
                              wraps=readout._compute_cortical_sdr2048) as sdr, \
                    patch.object(core, 'compute_stimulus_vec64', wraps=core.compute_stimulus_vec64) as stim:
                pole, = core.compute_clause_attractor_poles(prompt, loss_aware_fallback=aware)
                assert readout.last_top_pole_idx == -1
                assert tuple(sdr.call_args.args[0]) == tuple(old_address)
                if aware:
                    assert tuple(stim.call_args.args[0]) == tuple(core.encode_text(prompt))
                    assert len(stim.call_args_list) == len(sdr.call_args_list) + 1
                    assert not core.last_selected_ca3_pole_indices
                else:
                    assert tuple(stim.call_args.args[0]) == tuple(old_address)
                    assert len(stim.call_args_list) == len(sdr.call_args_list)
                assert not torch.equal(pole,readout.w_ca3_attractors[0])
        assert _digest(core) == before
