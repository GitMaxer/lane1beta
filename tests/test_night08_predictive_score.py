"""Predictive score receipts must preserve real token identity and finite geometry."""
import json
import random

import numpy as np
import pytest
import torch

from ziwago.cognition.language.predictive_readout import PredictiveCodingCorticalReadout
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def owner(d_token=64,vocab=16):
    return PredictiveCodingCorticalReadout(vocab_size=vocab,d_token=d_token,d_state=4*d_token,seed=12)


def digest(m):
    return data_sha256(export_runtime_tree(m))


@pytest.mark.parametrize('context,candidates', [
    ((0,1,2),[1.9,2.1]),
    ((False,1,2),[1,2]),
    ((0,1,2),[True,2]),
    ((0,1,2),[np.bool_(True),2]),
    ((0,1,2),[1,1]),
    ((0,1,2),[torch.tensor(1),2]),
    ((0,1.9,2),[1,2]),
    ((0,1,2),[-1,2]),
])
def test_score_requires_unique_integer_token_ids(context,candidates):
    m=owner();before=digest(m)
    with pytest.raises(ValueError):
        m.score_candidates(*context,torch.ones(64),torch.zeros(64),candidates)
    assert digest(m)==before


@pytest.mark.parametrize('which',['topic_nan','topic_inf','topic_overflow','projector_nan','projector_inf','embed_overflow','complex'])
def test_invalid_or_unrepresentable_prediction_receipt_fails_closed(which):
    m=owner();topic=torch.ones(64);l5=torch.zeros(64)
    if which=='topic_nan':topic[0]=float('nan')
    if which=='topic_inf':topic[0]=float('inf')
    if which=='topic_overflow':topic.fill_(1e38)
    if which=='projector_nan':m.w_readout[0,1]=float('nan')
    if which=='projector_inf':m.w_readout[0,1]=float('inf')
    if which=='embed_overflow':m.token_embed[2].fill_(1e38)
    if which=='complex':topic=topic+torch.ones_like(topic)*1j
    before=digest(m)
    with pytest.raises(ValueError):
        m.score_candidates(0,1,2,topic,l5,[1,2])
    assert digest(m)==before


@pytest.mark.parametrize('width',[8,64,96])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_valid_scores_exactly_match_historical_math(width,dtype):
    m=owner(width);gen=torch.Generator().manual_seed(7)
    a=torch.randn(width,generator=gen,dtype=dtype);b=torch.randn(width,generator=gen,dtype=dtype)
    ids=[np.int32(5),np.int64(1),9,7]
    before=digest(m)
    x=m.build_state_vectors_batch(torch.tensor([0]),torch.tensor([1]),torch.tensor([2]),a[None],b[None])
    expected=(x@m.w_readout[:,[int(i) for i in ids]]).flatten().tolist()
    result=m.score_candidates(np.int32(0),np.int64(1),2,a,b,ids)
    assert list(result)==list(map(int,ids)) and list(result.values())==expected
    assert digest(m)==before


def test_silent_finite_state_retains_zero_raw_response():
    m=owner();m.token_embed.zero_()
    before=digest(m)
    assert m.score_candidates(0,1,2,torch.zeros(64),torch.zeros(64),[1,2])=={1:0.,2:0.}
    assert m.score_candidates(0,1,2,torch.zeros(64),torch.zeros(64),[])=={}
    assert digest(m)==before


@pytest.mark.parametrize("dtype",[torch.bfloat16,torch.float16])
def test_predictive_score_keeps_autocast_receipt_exact(dtype):
    m=owner();gen=torch.Generator().manual_seed(7)
    a=torch.randn(64,generator=gen);b=torch.randn(64,generator=gen);ids=[8,1,7]
    with torch.autocast('cpu',dtype=dtype):
        x=m.build_state_vectors_batch(torch.tensor([0]),torch.tensor([1]),torch.tensor([2]),a[None],b[None])
        expected=(x@m.w_readout.index_select(1,torch.tensor(ids))).flatten().tolist()
        result=m.score_candidates(0,1,2,a,b,ids)
    assert list(result.values())==expected


def parity_receipt():
    random.seed(41); np.random.seed(41); torch.manual_seed(41)
    generator=torch.Generator().manual_seed(7)
    m=owner(64,50257);before=digest(m);receipts=[]
    for n in (1,8,48,256):
        a=torch.randn(64,generator=generator)
        b=torch.randn(64,generator=generator)
        ids=torch.randperm(50257,generator=generator)[:n].tolist()
        s=m.score_candidates(0,10,20,a,b,ids)
        receipts.append(dict(ids=list(s),scores=list(s.values())))
    assert digest(m)==before
    return dict(owner_sha=before,receipts_sha=data_sha256(receipts),
                counts=[len(r['ids']) for r in receipts],receipts=receipts)


if __name__=='__main__':
    print(json.dumps(parity_receipt(),sort_keys=True))
