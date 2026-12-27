"""Round04: actual apical cache decision boundary and receipt chronology."""
import math
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from test_v19_spiking_language import tiny_core
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.sleep import retain_ca3_pole_identity


def fixture():
    core = tiny_core()
    core._neuromod_reference = core._raw_neuromod_gains()
    core.apical_feedback_enabled = True
    readout = core.dendritic_plateau_readout
    for token_id in range(1,17):
        readout._ensure_token_col(token_id)
    core.spiking_language_loop.ensure_tokens(readout.col_to_tok)
    pole = torch.zeros(64)
    pole[0] = 1.
    raw = torch.zeros(64)
    raw[0] = .99
    raw[1] = math.sqrt(1.-.99**2)
    query = F.normalize(raw,dim=0)
    readout.w_ca3_attractors = pole[None].clone()
    readout.w_ca3_sdr = torch.zeros(1,2048)
    readout.w_ca3_salience = torch.ones(1)
    readout.upsert_episode_trace(0,[3,4,5])
    readout.apical_min_resonance = .985
    return core, readout, raw, query


def test_raised_resonance_threshold_reaches_real_mesh_cue_same_exact_query():
    core, ro, raw, query = fixture()
    old = core._language_apical_context(query)
    assert old["pole_idx"] == 0 and old["trace_status"] == "unique"
    assert .985 < old["resonance"] < .995
    ro.apical_min_resonance = .995
    assert ro.resolve_episode_pole(query)[0] is None
    tick = core.chemistry.tick
    # This is the real language input builder and physical Cortex/Mesh
    # path. Fix only syntax/context interventions to preserve the exact
    # prepared query under test, never replace a physical output.
    _, out, _, _ = core._language_token_components(
        raw, [], 0, syntax_context=torch.zeros_like(raw), syntax_state={},
        cortical_learning=False, hippocampal_learning=False,
        ablation={"hippo_pool":True,"ba44":True},tdr_context_scores={},
        use_tdr_context=False,include_auxiliary_heads=False,
        output_token_ids=ro.col_to_tok)
    receipt=core._last_mesh_context
    assert core.chemistry.tick > tick
    assert out.presented_input.numel() == 64
    assert receipt["ca3_trace_status"] == "below_resonance_threshold"
    assert receipt["ca3_pole_idx"] is None and not receipt["ca3_cue_available"]
    assert receipt["ca3_norm"] == receipt["ca3_resonance"] == 0.
    assert receipt["ca3_match_resonance"] == old["resonance"]


def test_lowered_threshold_reopens_same_previously_rejected_query():
    core,ro,_,query=fixture()
    ro.apical_min_resonance=.995
    closed=core._language_apical_context(query)
    assert closed["pole_idx"] is None and closed["trace_status"]=="below_resonance_threshold"
    ro.apical_min_resonance=.985
    reopened=core._language_apical_context(query)
    assert reopened["pole_idx"]==0 and reopened["trace"]==[3,4,5]
    assert reopened["resonance"]==closed["resonance"]


def test_returned_receipt_and_trace_are_not_mutable_cache_owner_aliases():
    core,ro,_,query=fixture()
    first=core._language_apical_context(query)
    before=data_sha256(core.export_runtime_state())
    first["trace"][0]=99
    first["pole_idx"]=None
    first["resonance"]=0.
    assert core._language_apical_context(query)["trace"]==[3,4,5]
    second=core._language_apical_context(query)
    assert second["pole_idx"]==0 and second["resonance"]>.985
    assert ro.episode_trace(0)==[3,4,5]
    torch.testing.assert_close(core._language_apical_cue(second,1),core.get_vec64(3),rtol=0,atol=0)
    assert data_sha256(core.export_runtime_state())==before


def test_full_state_restore_does_not_authenticate_a_forged_cache_receipt():
    core,ro,_,query=fixture()
    core._language_apical_context(query)
    original_stamp=core._language_apical_memory_stamp(ro)
    source=core.export_runtime_state()
    # Deliberately only change the derived receipt in an otherwise valid,
    # local disposable runtime snapshot, not any actual stored episode.
    saved_cache=source["core"]["_apical_episode_cache"]
    saved_cache["trace"][0]=99
    source_sha=data_sha256(source)
    core.load_runtime_state(source,remove_missing_attributes=True)
    assert data_sha256(core.export_runtime_state())==source_sha
    assert core._language_apical_memory_stamp(core.dendritic_plateau_readout)==original_stamp
    assert core._apical_episode_cache["trace"]==[99,4,5]
    assert core.dendritic_plateau_readout.episode_trace(0)==[3,4,5]
    # The old stamp can match exactly after same-owner restore; it is not
    # independent proof that the persisted semantic receipt was derived.
    recovered=core._language_apical_context(query)
    assert recovered["trace"]==[3,4,5] and recovered["pole_idx"]==0
    assert core._apical_episode_cache["trace"]==[3,4,5]


def test_direct_cache_receipt_mutation_is_not_a_valid_live_proof():
    core,ro,_,query=fixture()
    core._language_apical_context(query)
    core._apical_episode_cache["trace"][0]=99
    assert ro.episode_trace(0)==[3,4,5]
    assert core._language_apical_context(query)["trace"]==[3,4,5]


@pytest.mark.parametrize("bad",[float('nan'),float('inf'),True,"0.99"])
def test_invalid_threshold_rejects_before_reusing_previous_valid_cue(bad):
    core,ro,_,query=fixture()
    core._language_apical_context(query)
    ro.apical_min_resonance=bad
    before=data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError,match="apical_min_resonance"):
        core._language_apical_context(query)
    assert data_sha256(core.export_runtime_state())==before


def test_ordinary_hit_is_still_one_real_retrieval_and_raw_receipt_schema_is_old():
    core,ro,_,query=fixture()
    with patch.object(ro,"resolve_episode_pole",wraps=ro.resolve_episode_pole) as spy:
        a=core._language_apical_context(query)
        before=data_sha256(core.export_runtime_state())
        b=core._language_apical_context(query)
        assert spy.call_count==1
    assert a==b
    assert data_sha256(core.export_runtime_state())==before
    assert set(core._apical_episode_cache)=={"key","memory_stamp","pole_idx","resonance","trace","trace_status"}
    assert len(core._apical_episode_cache["memory_stamp"])==6


def test_versioned_registered_trace_mutation_and_pruning_positive_controls():
    core,ro,_,query=fixture()
    assert core._language_apical_context(query)["trace"]==[3,4,5]
    ro.upsert_episode_trace(0,[8,9])
    assert core._language_apical_context(query)["trace"]==[8,9]
    assert ro.register_episode_trace(0,[10,11])=="ambiguous"
    assert core._language_apical_context(query)["trace_status"]=="ambiguous"
    retain_ca3_pole_identity(core,[])
    assert core._language_apical_context(query)["trace_status"]=="no_poles"


def test_valid_receipt_full_rollback_and_relookup_preserve_raw_exact_sha():
    core,ro,_,query=fixture()
    first=core._language_apical_context(query)
    state=core.export_runtime_state()
    sha=data_sha256(state)
    core._language_apical_context(F.normalize(torch.arange(64,dtype=torch.float32),dim=0))
    core.load_runtime_state(state,remove_missing_attributes=True)
    assert data_sha256(core.export_runtime_state())==sha
    assert core._language_apical_context(query)==first
    assert data_sha256(core.export_runtime_state())==sha
