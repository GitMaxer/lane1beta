"""Role/filler source-span integrity at native CA3 query selection."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_v19_spiking_language import tiny_core
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.memory.role_filler import ThetaGammaRoleFillerBinder


def _learn(binder, roles):
    assert binder.register_emergent_stdp_bindings({
        canonical: (filler, .8) for canonical, filler in roles
    }) == len(roles)
    return binder


def _imprint(core, text):
    ids=core.clause_content_ids(core.encode_text(text))
    vec=core.compute_stimulus_vec64(ids)
    return ReadoutBanks._imprint_ca3_pole(
        core.dendritic_plateau_readout, vec, ids, [], 1.)


def test_native_ca3_role_binders_must_not_rebind_generated_canonical_text():
    torch.set_num_threads(1)
    core=tiny_core()
    binder=_learn(core.role_filler_binder,[
        ('basal dendrites','bottom-up'),('signals','basal')])
    original='bottom-up integrate basal'
    expected='basal dendrites integrate signals'
    corrupted='signals dendrites integrate signals'
    assert _imprint(core,expected)==0
    assert _imprint(core,corrupted)==1
    # Actual learned binder, actual text preparation, actual CA3 readout.
    poles=core.compute_clause_attractor_poles(original)
    assert core.last_selected_ca3_pole_indices==[0]
    assert len(poles)==1
    assert torch.equal(poles[0],core.dendritic_plateau_readout.w_ca3_attractors[0])
    assert binder.rewrite_utterance_to_canonical_for_ca3(
        original,binder.extract_slot_bindings(original))==expected


@pytest.mark.parametrize('roles,text,expected',[
    ([('signals','basal'),('basal dendrites','bottom-up')], 'BOTTOM-UP integrate BASAL',
      'basal dendrites integrate signals'),
    ([('basal','bottom-up'),('bottom-up','basal')], 'bottom-up and basal',
      'basal and bottom-up'),
    ([('signal','red apple'),('object','apple')], 'red apple, apple!',
      'signal, object!'),
    # Preserve preexisting full-length precedence on overlapping source spans.
    ([('A','red apple'),('B','apple pie crust')], 'red apple pie crust',
      'red B'),
])
def test_explicit_bindings_substitute_only_original_nonoverlapping_spans(roles,text,expected):
    binder=ThetaGammaRoleFillerBinder()
    assert binder.rewrite_utterance_to_canonical_for_ca3(text,dict(roles))==expected


def test_canonical_presence_is_complete_span_not_unrelated_substring():
    binder=_learn(ThetaGammaRoleFillerBinder(),[('cat','quux')])
    assert binder.extract_slot_bindings('educate quux')=={'cat':'quux'}
    assert binder.extract_slot_bindings('educate cat and quux')=={}


def test_learned_multiword_filler_cannot_be_fabricated_from_partial_word():
    binder=_learn(ThetaGammaRoleFillerBinder(),[('signal','red apple')])
    assert binder.extract_slot_bindings('bred applet')=={}
    assert binder.extract_slot_bindings('red apple!')=={'signal':'red apple'}
    assert binder.extract_slot_bindings('red applet')=={}


def test_nonoverlapping_role_projection_remains_literal_and_case_insensitive():
    binder=_learn(ThetaGammaRoleFillerBinder(),[
        ('signal','red apple'),('object','quux')])
    text='(Red Apple), quux and quux.'
    assert binder.extract_slot_bindings(text)=={'object':'quux','signal':'red apple'}
    assert binder.rewrite_utterance_to_canonical_for_ca3(
        text,binder.extract_slot_bindings(text))=='(signal), object and object.'


def test_empty_explicit_source_never_creates_unobserved_canonical_text():
    binder=ThetaGammaRoleFillerBinder()
    assert binder.rewrite_utterance_to_canonical_for_ca3('a ! b',{'signal':''})=='a ! b'
