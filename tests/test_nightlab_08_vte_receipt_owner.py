"""Actual native VTE winner must own the latest branch-local cue receipts."""
import copy
import random

import numpy as np
import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure
from ziwago.organism.trainer_handoff import data_sha256


# Only branch-local token-step state, not the global externally-observed
# conflict trace or a full report manufactured by the test.
_RECEIPTS=(
    "_last_ba44_syntax_context", "_last_ba44_syntax_state",
    "last_ba44_syntax_report", "_language_last_conflict",
    "_language_last_episode_conflict", "_language_last_apical_gate",
    "_last_mesh_context", "_last_pool_c_meta", "last_chemistry_actuation",
    "_language_conflict_streak", "_language_abstain_requested",
)

def _receipt(c):
    return {name: copy.deepcopy(getattr(c,name)) for name in _RECEIPTS
            if hasattr(c,name)}


def _assert_receipt_equal(a,b):
    assert set(a)==set(b)
    for name in a:
        if isinstance(a[name],torch.Tensor):
            assert torch.equal(a[name],b[name]),name
        else:
            assert a[name]==b[name],name


@pytest.fixture(autouse=True)
def seed_and_restore():
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.get_num_threads())
    random.seed(1);np.random.seed(1);torch.manual_seed(1);torch.set_num_threads(1)
    try:yield
    finally:
        random.setstate(state[0]);np.random.set_state(state[1])
        torch.set_rng_state(state[2]);torch.set_num_threads(state[3])


def _observe(c,monkeypatch):
    old=c._language_token_distribution
    rows={}
    def observed(q,prefix,pos,*args,**kwargs):
        out=old(q,prefix,pos,*args,**kwargs)
        rows[tuple(prefix)]=_receipt(c)
        return out
    monkeypatch.setattr(c,'_language_token_distribution',observed)
    return rows


def test_native_vte_winner_not_last_sibling_owns_syntax_and_conflict_receipts(tiny,monkeypatch):
    c=configure(tiny,True)
    rows=_observe(c,monkeypatch)
    result=c.pure_neural_generate_response('What neurons',max_tokens=3,beam_width=2,branch_factor=2)
    committed_prefix=tuple(result['token_evidence_trace'][-1]['prefix'])
    speculative_prefix=list(rows)[-1]
    assert committed_prefix==(10,10) and speculative_prefix==(5,10)
    expected=rows[committed_prefix]
    assert not torch.equal(expected['_last_ba44_syntax_context'],
                           rows[speculative_prefix]['_last_ba44_syntax_context'])
    assert expected['_language_last_conflict']!=rows[speculative_prefix]['_language_last_conflict']
    actual=_receipt(c)
    # The committed ledger is deliberately decorated at commit time, so
    # compare its immutable cue context rather than reclassifying the status.
    assert actual['last_chemistry_actuation']['evidence_ledger']==result['token_evidence_trace'][-1]
    for state in (actual,expected):
        state['last_chemistry_actuation'].pop('evidence_ledger')
    _assert_receipt_equal(actual,expected)
    assert result['ba44_syntax_telemetry']==expected['last_ba44_syntax_report']


def test_native_speculative_search_restores_preexisting_receipt_and_keeps_caller_owner(tiny,monkeypatch):
    c=configure(tiny,True)
    # Existing successful real generation yields a complete receipt before
    # the next speculative search. No synthetic telemetry or stubs.
    c.pure_neural_generate_response('What neurons',max_tokens=2)
    before=_receipt(c);q=c.compute_stimulus_vec64(c.encode_text('What neurons'))
    rows=_observe(c,monkeypatch)
    beams=c._synthesize_neural_beam_search(q,q,max_tokens=2,beam_width=2,branch_factor=2)
    assert beams and rows
    _assert_receipt_equal(_receipt(c),before)
    # Retain exact post-distribution receipts in each candidate snapshot.
    for beam in beams:
        c.load_language_branch_state(beam['dynamic_state'])
        expected=copy.deepcopy(rows[tuple(beam['evidence_trace'][-1]['prefix'])])
        # Compact branch state does not duplicate its independently carried
        # evidence trace. Publication later reattaches the selected ledger.
        expected['last_chemistry_actuation'].pop('evidence_ledger')
        _assert_receipt_equal(_receipt(c),expected)
        assert 'evidence_ledger' not in c.last_chemistry_actuation


def test_native_silent_speculative_search_does_not_materialize_absent_root_receipts(tiny):
    c=configure(tiny,False)
    before=_receipt(c);q=c.compute_stimulus_vec64(c.encode_text('What neurons'))
    beams=c._synthesize_neural_beam_search(q,q,max_tokens=1)
    assert len(beams)==1 and beams[0]['finish_reason']=='no_mesh_event'
    _assert_receipt_equal(_receipt(c),before)

def test_compact_branch_snapshot_omits_duplicated_evidence_ledger_and_history(tiny):
    c=configure(tiny,True)
    result=c.pure_neural_generate_response('What neurons',max_tokens=2)
    assert c.last_chemistry_actuation['evidence_ledger']==result['token_evidence_trace'][-1]
    anchor=_receipt(c)
    compact=c.export_language_dynamic_state(include_synapse_matrices=False,include_evidence_trace=False)
    root=compact['core'];paths=root['paths']
    assert ('last_token_evidence_trace',) not in paths
    value=root['values'][paths.index(('last_chemistry_actuation',))]
    assert 'evidence_ledger' not in value
    _assert_receipt_equal(_receipt(c),anchor)
