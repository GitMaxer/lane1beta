"""Existing staged CA3 append must preserve exact retained identity."""
from copy import deepcopy
import pytest
import torch

from ziwago.cognition.language.ca3_batch import (
    binding, compile_append_candidate, stage_candidate, audit_append_candidate,
    TENSORS, _hash,
)
from ziwago.organism.slot_binding import fingerprint_tensor
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from tools.experiment_ca3_batch import fixture, COORD, native_serial

TAGS={0:"live_experience"}


def owner_sha(x):
    return data_sha256(export_runtime_tree(x))


def reseal(package):
    """Recompute all public hashes. Self-consistency is not authorization."""
    manifest=package["manifest"]
    manifest["fields"]={k:fingerprint_tensor(package["payload"][k]) for k in TENSORS}
    manifest["links"]={str(k):v for k,v in package["payload"]["w_ca3_episode_links"].items()}
    manifest["payload_sha256"]=_hash({k:v for k,v in manifest.items() if k!="payload_sha256"})


@pytest.mark.parametrize("field",["w_ca3_attractors","w_ca3_sdr"])
def test_staging_rejects_signed_zero_substitution_in_retained_pole(field):
    base,episodes,_=fixture(count=2)
    if field=="w_ca3_attractors":
        base.w_ca3_attractors[0,0]=-0.
        base.w_ca3_attractors[0]=torch.nn.functional.normalize(base.w_ca3_attractors[0],dim=0)
    else:
        base.w_ca3_sdr[0,0]=-0.
    assert torch.signbit(getattr(base,field)[0,0])
    before=owner_sha(base)
    candidate=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    candidate["payload"][field][0,0]=0.
    assert torch.equal(candidate["payload"][field][:1],getattr(base,field))
    assert fingerprint_tensor(candidate["payload"][field][:1])!=fingerprint_tensor(getattr(base,field))
    reseal(candidate)
    with pytest.raises(ValueError,match="preexisting CA3 pole"):
        stage_candidate(base,candidate,TAGS,coordinate_sha256=COORD)
    assert owner_sha(base)==before


@pytest.mark.parametrize("field,value",[
    ("source_id",""),("source_id",123),("row",True),("cue_sha256","x"*64)])
def test_stage_enforces_source_row_receipt_identity(field,value):
    base,episodes,_=fixture(count=2);before=owner_sha(base)
    candidate=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    candidate["manifest"]["source_rows"][0][field]=value
    reseal(candidate)
    with pytest.raises(ValueError,match="source|provenance"):
        stage_candidate(base,candidate,TAGS,coordinate_sha256=COORD)
    assert owner_sha(base)==before


def test_stage_rejects_relabelled_slot_type():
    base,episodes,_=fixture(count=1);before=owner_sha(base)
    candidate=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    candidate["manifest"]["slot_type"]="unrelated"
    reseal(candidate)
    with pytest.raises(ValueError,match="manifest"):
        stage_candidate(base,candidate,TAGS,coordinate_sha256=COORD)
    assert owner_sha(base)==before


def test_compiler_requires_exact_integer_origin_row_identity():
    base,episodes,_=fixture(count=1);before=owner_sha(base)
    with pytest.raises(ValueError,match="origins"):
        compile_append_candidate(base,episodes,{False:"live_experience"},coordinate_sha256=COORD)
    assert owner_sha(base)==before


def _probe(name,kind,row,query):
    return dict(source_id=name,kind=kind,expected_row=row,cue=query,
                split="heldout",coordinate_sha256=COORD)


@pytest.mark.parametrize("duplicate",["training","heldout"])
def test_native_equivalent_positive_rescaling_is_not_an_independent_probe(duplicate):
    base,episodes,novel=fixture(count=1);before=owner_sha(base)
    candidate=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    retained=base.w_ca3_attractors[0]+.01*novel
    acquired=episodes[0]["cue"]+.01*novel
    probes=[_probe("retained","retention",0,retained),
            _probe("acquired","acquisition",1,acquired),
            _probe("absent","abstention",-1,novel)]
    if duplicate=="training":probes[1]["cue"]=2*episodes[0]["cue"]
    else:probes.append(_probe("disguised","acquisition",1,2*acquired))
    assert torch.equal(torch.nn.functional.normalize(
        episodes[0]["cue"] if duplicate=="training" else acquired,dim=0),
        torch.nn.functional.normalize(
        probes[1]["cue"] if duplicate=="training" else probes[-1]["cue"],dim=0))
    with pytest.raises(ValueError,match="Reused training or heldout cue"):
        audit_append_candidate(base,candidate,TAGS,probes,coordinate_sha256=COORD,
            expected_probes_sha256=data_sha256(tuple(probes)))
    assert owner_sha(base)==before


def test_valid_signed_zero_append_remains_native_exact_and_caller_owned():
    base,episodes,novel=fixture(count=3)
    base.w_ca3_sdr[0,0]=-0.
    before=owner_sha(base)
    candidate=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    state=stage_candidate(base,candidate,TAGS,coordinate_sha256=COORD)
    serial=native_serial(base,episodes)
    assert all(fingerprint_tensor(state[k])==fingerprint_tensor(getattr(serial,k)) for k in TENSORS)
    assert torch.signbit(state["w_ca3_sdr"][0,0])
    assert owner_sha(base)==before
    old=fingerprint_tensor(candidate["payload"]["w_ca3_sdr"])
    state["w_ca3_sdr"][0,0]=2.
    assert owner_sha(base)==before and fingerprint_tensor(candidate["payload"]["w_ca3_sdr"])==old


def test_stage_cannot_relabel_existing_native_link_as_boolean_row():
    base,episodes,_=fixture(count=3)
    # Legitimate explicit native row-to-row link; the original row ID is 0.
    base=native_serial(base,episodes[:1])
    base.w_ca3_episode_links={0:1}
    tags={0:"live_experience",1:"bootstrap_pack"}
    before=owner_sha(base)
    candidate=compile_append_candidate(base,episodes[1:],tags,coordinate_sha256=COORD)
    candidate["payload"]["w_ca3_episode_links"]={False:True}
    assert candidate["payload"]["w_ca3_episode_links"]==base.w_ca3_episode_links
    reseal(candidate)
    with pytest.raises(ValueError,match="link"):
        stage_candidate(base,candidate,tags,coordinate_sha256=COORD)
    assert owner_sha(base)==before


def test_empty_relabelled_package_is_not_an_append_witness():
    base,episodes,_=fixture(count=1);before=owner_sha(base)
    candidate=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    candidate["manifest"]["source_rows"]=[]
    candidate["manifest"]["memory_origin"]={"rows":1,"tags":{"0":"live_experience"}}
    candidate["payload"]={k:getattr(base,k).clone() for k in TENSORS}
    candidate["payload"]["w_ca3_episode_links"]=dict(base.w_ca3_episode_links)
    reseal(candidate)
    with pytest.raises(ValueError,match="source row count"):
        stage_candidate(base,candidate,TAGS,coordinate_sha256=COORD)
    assert owner_sha(base)==before


def test_signed_zero_cue_alias_not_an_independent_training_probe():
    base,episodes,novel=fixture(count=1)
    cue=episodes[0]["cue"]
    cue[0]=0.
    assert not torch.signbit(cue[0])
    candidate=compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    alias=cue.clone();alias[0]=-0.
    assert fingerprint_tensor(cue)!=fingerprint_tensor(alias)
    assert torch.equal(torch.nn.functional.normalize(cue,dim=0),torch.nn.functional.normalize(alias,dim=0))
    probes=[_probe("retained","retention",0,base.w_ca3_attractors[0]+.01*novel),
            _probe("acquired","acquisition",1,alias),_probe("absent","abstention",-1,novel)]
    before=owner_sha(base)
    with pytest.raises(ValueError,match="Reused training or heldout cue"):
        audit_append_candidate(base,candidate,TAGS,probes,coordinate_sha256=COORD,
            expected_probes_sha256=data_sha256(tuple(probes)))
    assert owner_sha(base)==before
