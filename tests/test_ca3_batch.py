from copy import deepcopy
import pytest
import torch

from ziwago.cognition.language.ca3_batch import (
    compile_append_candidate, stage_candidate, native_cleanup_scores, binding, TENSORS,
)
from tools.experiment_ca3_batch import fixture, native_serial, run, COORD


def test_native_serial_and_batch_state_exact_with_existing_live_origin():
    base, eps, _ = fixture(count=4)
    before = binding(base, {0: "live_experience"}, coordinate_sha256=COORD)
    candidate = compile_append_candidate(base, eps, {0: "live_experience"}, coordinate_sha256=COORD)
    state = stage_candidate(base, candidate, {0: "live_experience"}, coordinate_sha256=COORD)
    serial = native_serial(base, eps)
    assert all(torch.equal(state[k], getattr(serial, k)) for k in TENSORS)
    assert state["w_ca3_episode_links"] == serial.w_ca3_episode_links
    assert candidate["manifest"]["memory_origin"]["tags"] == {
        "0": "live_experience", "1": "bootstrap_pack", "2": "bootstrap_pack",
        "3": "bootstrap_pack", "4": "bootstrap_pack"}
    assert binding(base, {0: "live_experience"}, coordinate_sha256=COORD) == before


@pytest.mark.parametrize("kind", ["existing", "within", "heldout", "closed", "wrong_basis", "truncate", "missing_origin"])
def test_unsafe_or_ambiguous_batch_refused_without_mutation(kind):
    base, eps, _ = fixture(count=3)
    before = binding(base, {0: "live_experience"}, coordinate_sha256=COORD)
    tags = {0: "live_experience"}
    if kind == "existing":
        eps[0]["cue"] = base.w_ca3_attractors[0].clone()
    elif kind == "within":
        eps[1]["cue"] = eps[0]["cue"].clone()
    elif kind == "heldout":
        eps[0]["split"] = "heldout"
    elif kind == "closed":
        eps[0]["learning_enabled"] = False
        eps[0]["f_mod"] = 0.
    elif kind == "wrong_basis":
        eps[0]["coordinate_sha256"] = "0"*64
    elif kind == "truncate":
        eps[0]["response_ids"] = list(range(base.max_pos+1))
    else:
        tags = {}
    with pytest.raises(ValueError):
        compile_append_candidate(base, eps, tags, coordinate_sha256=COORD)
    assert binding(base, {0: "live_experience"}, coordinate_sha256=COORD) == before


def test_stage_rejects_stale_binding_and_tampered_payload():
    base, eps, _ = fixture(count=3)
    candidate = compile_append_candidate(base, eps, {0: "live_experience"}, coordinate_sha256=COORD)
    before = binding(base, {0: "live_experience"}, coordinate_sha256=COORD)
    broken = deepcopy(candidate)
    broken["payload"]["w_ca3_sdr"][1, 0] += .1
    with pytest.raises(ValueError, match="digest"):
        stage_candidate(base, broken, {0: "live_experience"}, coordinate_sha256=COORD)
    assert binding(base, {0: "live_experience"}, coordinate_sha256=COORD) == before
    stale = deepcopy(base)
    stale.sdr_column_usage[0] += .25
    with pytest.raises(ValueError, match="changed"):
        stage_candidate(stale, candidate, {0: "live_experience"}, coordinate_sha256=COORD)


def test_native_recall_heldout_and_no_match():
    torch.set_num_threads(1)
    result, _ = run(seed=41, count=10, variants=2)
    assert result["native_correct"] == result["exact_trace_recalled"] == 20
    assert result["train_episodes"] == 10
    assert result["native_vs_batched_top_index_mismatches"] == 0
    assert result["native_score_max_abs_error"] < 2e-6
    assert result["orthogonal_novel_query_abstained"] and result["existing_live_episode_preserved"]


def _audit_probe(kind,row,cue):
    return {'source_id':'heldout-'+kind,'kind':kind,'expected_row':row,
            'split':'heldout','coordinate_sha256':COORD,'cue':cue}


@pytest.mark.parametrize('competing',[False,True])
def test_native_probe_audit_detects_competition(competing):
    from ziwago.cognition.language.ca3_batch import audit_append_candidate
    from ziwago.organism.trainer_handoff import data_sha256
    base,eps,novel=fixture(count=1);tags={0:'live_experience'}
    candidate=compile_append_candidate(base,eps,tags,coordinate_sha256=COORD)
    staged=stage_candidate(base,candidate,tags,coordinate_sha256=COORD)
    assert torch.equal(staged['w_ca3_attractors'][:1],base.w_ca3_attractors)
    mixed=.6*base.w_ca3_attractors[0]+.8*eps[0]['cue'] if competing else base.w_ca3_attractors[0]+.01*novel
    probes=[_audit_probe('retention',0,mixed),_audit_probe('acquisition',1,eps[0]['cue']+.01*novel),
            _audit_probe('abstention',-1,novel)]
    before=binding(base,tags,coordinate_sha256=COORD);base.last_top_pole_idx=777
    report=audit_append_candidate(base,candidate,tags,probes,coordinate_sha256=COORD,expected_probes_sha256=data_sha256(tuple(probes)))
    assert report['supplied_probes_pass'] is not competing and report['all_rows_probed']
    assert not report['release_permitted'] and base.last_top_pole_idx==777
    assert binding(base,tags,coordinate_sha256=COORD)==before
    if competing:
        row=report['probes'][0];assert row['baseline_row']==0 and row['candidate_row']==1
        serial=native_serial(base,eps);serial.clean_up_stimulus_in_ca3_attractor(mixed)
        assert serial.last_top_pole_idx==1
    probes[1]['cue']=eps[0]['cue']
    with pytest.raises(ValueError,match='Reused training'):
        audit_append_candidate(base,candidate,tags,probes,coordinate_sha256=COORD,expected_probes_sha256=data_sha256(tuple(probes)))
