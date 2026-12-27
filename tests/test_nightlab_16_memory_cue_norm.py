"""Finite raw inputs need usable native FP32 norms, not merely finite entries."""
import math
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F

from tools.experiment_ca3_batch import fixture, COORD, native_serial
from ziwago.cognition.language.ca3_batch import (
    compile_append_candidate, stage_candidate, audit_append_candidate,
    binding, native_cleanup_scores, TENSORS)
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree

TAGS={0:"live_experience"}


def owner_sha(x): return data_sha256(export_runtime_tree(x))


def probe(name,kind,row,query,sdr=None):
    v=dict(source_id=name,kind=kind,expected_row=row,cue=query,
           split="heldout",coordinate_sha256=COORD)
    if sdr is not None:v["query_sdr"]=sdr
    return v


def probes_for(base,episodes,novel,absent,sdr=None):
    return [probe("retained","retention",0,base.w_ca3_attractors[0]+.01*novel),
            probe("acquired","acquisition",1,episodes[0]["cue"]+.01*novel),
            probe("absent","abstention",-1,absent,sdr)]


def native(owner,q,sdr=None):
    obj=SimpleNamespace(**{name:getattr(owner,name) for name in TENSORS})
    _,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(obj,q,sdr)
    return obj.last_top_pole_idx,float(poles[0][0]) if poles else None


def huge(q):
    result=q*1e21
    assert torch.isfinite(result).all() and torch.isinf(result.norm())
    assert not F.normalize(result,dim=0).count_nonzero()
    return result


def test_compiler_rejects_normalization_overflow_before_emitting_bad_package():
    base,episodes,_=fixture(count=1);before=owner_sha(base)
    episodes[0]["cue"]=huge(episodes[0]["cue"])
    with pytest.raises(ValueError,match="invalid cue|norm"):
        compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    assert owner_sha(base)==before


@pytest.mark.parametrize("with_sdr",[False,True])
def test_actual_audit_cannot_count_destroyed_known_direction_as_heldout_absence(with_sdr):
    base,episodes,novel=fixture(count=1);before=owner_sha(base)
    candidate=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    receiver=native_serial(base,episodes)
    known=episodes[0]["cue"]+.01*novel
    sdr=receiver.w_ca3_sdr[1].clone() if with_sdr else None
    assert native(receiver,known,sdr)[0]==1
    assert native(receiver,huge(known),sdr)[0]==-1
    probes=probes_for(base,episodes,novel,huge(known),sdr)
    with pytest.raises(ValueError,match="invalid probe cue|norm"):
        audit_append_candidate(base,candidate,TAGS,probes,coordinate_sha256=COORD,
            expected_probes_sha256=data_sha256(tuple(probes)))
    assert owner_sha(base)==before


def test_vectorized_offline_cleanup_does_not_report_overflow_as_abstention():
    base,episodes,novel=fixture(count=1);before=owner_sha(base)
    receiver=native_serial(base,episodes);receiver_before=owner_sha(receiver)
    queries=torch.stack([novel,huge(episodes[0]["cue"])])
    with pytest.raises(ValueError,match="query cues|norm"):
        native_cleanup_scores(receiver,queries)
    assert owner_sha(base)==before and owner_sha(receiver)==receiver_before


def test_existing_state_unit_norm_guard_rejects_even_finite_huge_poles():
    base,_,_=fixture(count=1)
    base.w_ca3_attractors[0]=huge(base.w_ca3_attractors[0])
    before=owner_sha(base)
    with pytest.raises(ValueError,match="unit vectors"):
        binding(base,TAGS,coordinate_sha256=COORD)
    assert owner_sha(base)==before


@pytest.mark.parametrize("amplitude",[0.,1e-20,1e-9])
def test_existing_learning_cue_lower_bound_preserved(amplitude):
    base,episodes,_=fixture(count=1);before=owner_sha(base)
    episodes[0]["cue"]*=amplitude
    with pytest.raises(ValueError,match="invalid cue|norm"):
        compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    assert owner_sha(base)==before


def test_offline_vectorized_helper_preserves_eventless_zero_cue_diagnostic():
    base,episodes,_=fixture(count=1);receiver=native_serial(base,episodes)
    before=owner_sha(receiver)
    scores,selected=native_cleanup_scores(receiver,torch.zeros(1,64))
    assert not scores.count_nonzero() and selected.tolist()==[-1]
    assert owner_sha(receiver)==before


def test_finite_large_norm_training_remains_identical_to_native_serial():
    base,episodes,_=fixture(count=2);before=owner_sha(base)
    # Large finite norm remains usable: do not reject magnitude arbitrarily.
    episodes[0]["cue"]*=1e15
    assert math.isfinite(float(episodes[0]["cue"].norm()))
    candidate=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    staged=stage_candidate(base,candidate,TAGS,coordinate_sha256=COORD)
    serial=native_serial(base,episodes)
    # Full byte identities include signed-zero and not just numerical equality.
    assert data_sha256(staged)==data_sha256({**{k:getattr(serial,k) for k in TENSORS},
                                           "w_ca3_episode_links":serial.w_ca3_episode_links})
    assert owner_sha(base)==before


def _hybrid_query(base,novel):
    w=F.normalize(base.w_ca3_attractors[0],dim=0)
    t=F.normalize(novel-(novel@w)*w,dim=0)
    q=.01001*w+math.sqrt(1-.01001**2)*t
    sdr=base.w_ca3_sdr[0].clone()
    return q,sdr


def test_finite_huge_weighted_sdr_cannot_manufacture_audit_abstention():
    base,episodes,novel=fixture(count=1);before=owner_sha(base)
    candidate=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    receiver=native_serial(base,episodes)
    q,sdr=_hybrid_query(base,novel)
    massive=huge(sdr)
    assert native(base,q,sdr)[0]==native(receiver,q,sdr)[0]==0
    assert native(base,q,massive)[0]==native(receiver,q,massive)[0]==-1
    probes=probes_for(base,episodes,novel,q,massive)
    with pytest.raises(ValueError,match="SDR|norm"):
        audit_append_candidate(base,candidate,TAGS,probes,coordinate_sha256=COORD,
            expected_probes_sha256=data_sha256(tuple(probes)))
    assert owner_sha(base)==before


def test_vectorized_offline_cleanup_rejects_weighted_sdr_norm_overflow():
    base,episodes,novel=fixture(count=1)
    receiver=native_serial(base,episodes);before=owner_sha(receiver)
    q,sdr=_hybrid_query(base,novel)
    with pytest.raises(ValueError,match="SDR|norm"):
        native_cleanup_scores(receiver,q.unsqueeze(0),huge(sdr).unsqueeze(0))
    assert owner_sha(receiver)==before


def test_hybrid_scoring_rejects_nonfinite_weighted_bank_row_norm_not_cold_storage():
    base,episodes,novel=fixture(count=1)
    # Finite legacy storage outside native imprint's ordinary magnitude
    # range: structurally valid but actual IDF-weighted row norm overflows.
    base.w_ca3_sdr[0,0]=1e21
    before=owner_sha(base)
    assert torch.isfinite(base.w_ca3_sdr).all()
    assert torch.isinf((base.w_ca3_sdr / base.sdr_column_usage.sqrt()).norm(dim=1)).any()
    # No-SDR scoring does not consume and need not validate these norms.
    cold,ids=native_cleanup_scores(base,base.w_ca3_attractors[:1])
    assert ids.tolist()==[0] and torch.isfinite(cold).all()
    with pytest.raises(ValueError,match="SDR|norm"):
        native_cleanup_scores(base,base.w_ca3_attractors[:1],torch.ones(1,2048))
    # Actual checked stage remains a cold package, but hybrid audit cannot
    # certify such a state when an actual SDR cue is consumed.
    pack=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    probes=probes_for(base,episodes,novel,novel,torch.zeros(2048))
    with pytest.raises(ValueError,match="SDR|norm"):
        audit_append_candidate(base,pack,TAGS,probes,coordinate_sha256=COORD,
            expected_probes_sha256=data_sha256(tuple(probes)))
    assert owner_sha(base)==before


def test_valid_zero_sdr_and_zero_weighted_bank_row_remain_usable():
    base,episodes,novel=fixture(count=1)
    base.w_ca3_sdr[0].zero_()
    before=owner_sha(base)
    scores,selected=native_cleanup_scores(base,base.w_ca3_attractors[:1],torch.zeros(1,2048))
    assert torch.isfinite(scores).all() and selected.tolist()==[0]
    assert owner_sha(base)==before
