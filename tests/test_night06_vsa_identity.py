"""Actual BPE/SDR owners must not fabricate token or tree identities."""
from pathlib import Path
import json
import random

import numpy as np
import pytest
import torch

from ziwago.core.sdr import CompositionalVSABPEEncoder,HashedCorticalSDREncoder
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def digest(obj): return data_sha256(export_runtime_tree(obj))


def make_encoder(tmp_path, vocab=None, merges=None):
    if vocab is None:vocab={"a":0,"b":1,"c":2,"ab":3,"abc":4,"abab":5,"orphan":7}
    vp=tmp_path/"vocab.json";mp=tmp_path/"merges.txt"
    vp.write_text(json.dumps(vocab))
    mp.write_text(merges or "#version: 0.2\na b\nab c\nab ab\n")
    return CompositionalVSABPEEncoder(str(vp),str(mp),n_base=3,seed=19)


@pytest.mark.parametrize("bad",[False,True,.9,1.0,"1",np.bool_(True),torch.tensor(True),
                                torch.tensor([1]),torch.tensor(1.0),-1])
def test_native_bpe_scalar_id_must_not_alias_a_real_token(tmp_path,bad):
    e=make_encoder(tmp_path)
    anchor=digest(e)
    for fn in (e.decompose_to_base_tokens,e.encode_token_id,e.project_token_to_cortex):
        with pytest.raises(ValueError,match="token ID|BPE"):
            fn(bad)
        assert digest(e)==anchor
    with pytest.raises(ValueError,match="token ID|BPE"):
        e.compile_cortical_table([0,bad,3])
    assert digest(e)==anchor


@pytest.mark.parametrize("tree", [
    {3:(-1,1)},
    {3:(False,1)},
    {3:(0.0,1)},
    {3:(torch.tensor(True),0)},
    {3:("0",1)},
    {3:(4,1),4:(-1,0)}, # non-topological DFS path too
    {3:(4,1),4:(True,0)},
    {3:(0,)},
    {3:(0,1,2)},
])
def test_bpe_child_identity_is_never_rewritten_or_invented(tmp_path,tree):
    e=make_encoder(tmp_path)
    e.bpe_children=tree
    anchor=digest(e)
    for f in (e.decompose_to_base_tokens,e.encode_token_id,e.project_token_to_cortex):
        with pytest.raises(ValueError,match="BPE|token ID"):
            f(3)
        assert digest(e)==anchor


@pytest.mark.parametrize("vocab",[
    {"a":0,"b":0,"ab":3},
    {"a":False,"b":1,"ab":3},
    {"a":0.0,"b":1,"ab":3},
    {"a":-1,"b":1,"ab":3},
    {"a":"0","b":1,"ab":3},
    {},
])
def test_vocab_must_not_declare_ambiguous_or_noninteger_identity(tmp_path,vocab):
    with pytest.raises(ValueError,match="vocab|token ID|BPE"):
        make_encoder(tmp_path,vocab)


def test_native_valid_sparse_vocabulary_non_topological_tree_and_repeated_leaves(tmp_path):
    e=make_encoder(tmp_path)
    e.bpe_children={3:(4,4),4:(np.int64(1),torch.tensor(0))}
    assert e.decompose_to_base_tokens(3)==[1,0,1,0]
    assert e.decompose_to_base_tokens(7)==[7]
    s=e.encode_token_id(np.int64(3));t=e.encode_token_id(torch.tensor(3))
    assert torch.equal(s,t)
    assert e.compile_cortical_table([0,5,7]).shape==(3,64)


@pytest.mark.parametrize("bad",[
    torch.tensor([False,True]),
    torch.tensor([.1,1.9]),
    torch.tensor([0.,1.]),
    torch.tensor([0+2j,1+0j]),
    torch.tensor([-1,1]),
    torch.tensor([[0,1]]),
])
def test_hashed_local_learning_rejects_non_tokens_before_weights_mutate(bad):
    e=HashedCorticalSDREncoder(seed=21)
    anchor=digest(e)
    with pytest.raises(ValueError,match="token ID"):
        e.encode_tokens(bad,learn=True)
    assert digest(e)==anchor


@pytest.mark.parametrize("bad_lr",[float("nan"),float("inf"),-float("inf")])
def test_hash_learning_rejects_nonfinite_lr_before_weight_write(bad_lr):
    e=HashedCorticalSDREncoder(seed=21)
    anchor=digest(e)
    with pytest.raises(ValueError,match="lr|finite"):
        e.encode_tokens(torch.tensor([0,1]),learn=True,lr=bad_lr)
    assert digest(e)==anchor


@pytest.mark.parametrize("kind",["complex","overflow","negative_counter","fractional_counter",
                                 "boolean_counter","tensor_mask_counter"])
def test_hashed_restore_validates_raw_and_materialized_values_atomically(kind):
    e=HashedCorticalSDREncoder(seed=21)
    e.encode_tokens(torch.tensor([1,3]),learn=True)
    receipt=e.export_state_dict()
    if kind=="complex":receipt["micro_weights"]=receipt["micro_weights"].to(torch.complex64)+.5j
    elif kind=="overflow":receipt["micro_weights"]=torch.full_like(e.micro_weights,1e100,dtype=torch.float64)
    elif kind=="negative_counter":receipt["learn_updates"]=-.3
    elif kind=="fractional_counter":receipt["learn_updates"]=2.9
    elif kind=="boolean_counter":receipt["learn_updates"]=True
    elif kind=="tensor_mask_counter":receipt["learn_updates"]=torch.tensor([True])
    anchor=digest(e)
    with pytest.raises(ValueError,match="micro_weights|learn_updates|finite"):
        e.load_state_dict(receipt)
    assert digest(e)==anchor


@pytest.mark.parametrize("dtype",[torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64])
def test_valid_discrete_hashed_batch_has_exact_same_learning(dtype):
    a=HashedCorticalSDREncoder(seed=21);b=HashedCorticalSDREncoder(seed=21)
    s=a.encode_tokens(torch.tensor([1,3,7],dtype=dtype),learn=True)
    t=b.encode_tokens(torch.tensor([1,3,7],dtype=torch.long),learn=True)
    assert torch.equal(s,t) and digest(a)==digest(b)


def real_flat(tmp_path):
    from test_v19_spiking_language import tiny_core
    random.seed(19);np.random.seed(19);torch.manual_seed(19)
    c=tiny_core()
    c.vsa_encoder=make_encoder(tmp_path)
    c._vec64_cache={}
    c._id_to_token_raw=dict(c.vsa_encoder.id_to_token)
    c._id_to_token_raw[c.eos_token_id]="<|endoftext|>"
    return c


@pytest.mark.parametrize("bad",[True,.1,torch.tensor([1]),-1])
def test_actual_flat_vector_cache_rejects_nonidentity_before_hit_or_miss(tmp_path,bad):
    c=real_flat(tmp_path)
    c.get_vec64(0);c.get_vec64(1)
    anchor=data_sha256(c.export_runtime_state())
    with pytest.raises(ValueError,match="token ID"):
        c.get_vec64(bad)
    assert data_sha256(c.export_runtime_state())==anchor


def test_actual_stimulus_preflights_every_raw_identity_before_cache_or_temporal_writes(tmp_path):
    c=real_flat(tmp_path)
    anchor=data_sha256(c.export_runtime_state())
    with pytest.raises(ValueError,match="token ID"):
        c.compute_stimulus_vec64([3,False])
    assert data_sha256(c.export_runtime_state())==anchor


@pytest.mark.parametrize("warm",[False,True])
def test_actual_flat_returned_vsa_vector_cannot_mutate_future_physical_stimulus(tmp_path,warm):
    c=real_flat(tmp_path)
    expected=c.vsa_encoder.project_token_to_cortex(3)
    if warm:c.get_vec64(3)
    out=c.get_vec64(3)
    assert torch.equal(out,expected)
    before=data_sha256(c.export_runtime_state())
    out.fill_(99.)
    assert data_sha256(c.export_runtime_state())==before
    actual=c.get_vec64(3)
    assert torch.equal(actual,expected)
    assert c._vec64_cache[3].data_ptr()!=actual.data_ptr()
    c.life.training_active=False
    real=c.life.tick(c,actual,route_lock_ids=[0,1])
    assert c.chemistry.tick==1
    assert torch.isfinite(real.combined_spikes).all()
