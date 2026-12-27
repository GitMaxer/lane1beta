"""Actual native retention measurement must not let the baseline test rehearse."""
import copy
import random

import numpy as np
import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure
from ziwago.evaluation import gates
from ziwago.organism.trainer_handoff import data_sha256


def _sha(c):
    return data_sha256(c.export_runtime_state())


@pytest.fixture(autouse=True)
def seed_and_restore():
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.get_num_threads())
    random.seed(1);np.random.seed(1);torch.manual_seed(1);torch.set_num_threads(1)
    try:yield
    finally:
        random.setstate(state[0]);np.random.set_state(state[1])
        torch.set_rng_state(state[2]);torch.set_num_threads(state[3])


def _observe(c,monkeypatch):
    prior=c.pure_neural_generate_response
    rows=[]
    def record(prompt,*args,**kwargs):
        start=_sha(c);tick=int(c.chemistry.tick)
        output=prior(prompt,*args,**kwargs)
        rows.append(dict(prompt=prompt,start=start,end=_sha(c),start_tick=tick,
                         end_tick=int(c.chemistry.tick),tokens=output.get('selected_surface_token_ids'),
                         finish=output.get('generation_finish_reason')))
        return output
    monkeypatch.setattr(c,'pure_neural_generate_response',record)
    return rows


@pytest.mark.parametrize('eventful',[True,False])
def test_native_retention_baseline_is_independent_of_filler_trajectory(tiny,monkeypatch,eventful):
    c=configure(tiny,eventful)
    # Use one actual filler chunk to bound CPU work. IDs are synthetic and
    # deterministic; no claim that this tiny organism learns the random fact.
    nonce=iter(['a1b2c3d4','e5f6a7b8','9012abcd'])
    monkeypatch.setattr(gates.secrets,'token_hex',lambda _n:next(nonce))
    rows=_observe(c,monkeypatch);anchor=_sha(c)
    score,detail=gates._measure_retention(c,1.)
    assert detail['available'] and len(rows)==4
    source,pretest,filler,posttest=rows
    assert source['prompt'].startswith('Evaluation log:') and filler['prompt'].startswith('Unrelated filler:')
    assert pretest['prompt']==posttest['prompt']
    assert all(r['end_tick']>r['start_tick'] for r in rows)
    # The test response is an intervention: its recurrent state, the
    # physical tick budget and reafference must not become retention input.
    assert filler['start_tick']==source['end_tick']
    assert filler['start']==source['end']
    assert filler['start']!=pretest['end']
    assert posttest['start']==filler['end']
    assert _sha(c)==anchor
    assert score in (0.,float(detail['filler_tokens']))


def test_native_retention_early_error_releases_nested_and_outer_transactions(tiny,monkeypatch):
    c=configure(tiny,True)
    prior=c.pure_neural_generate_response;seen=[]
    def fail_after_real_query(prompt,*args,**kwargs):
        result=prior(prompt,*args,**kwargs)
        seen.append((prompt,int(c.chemistry.tick)))
        if len(seen)==2:raise RuntimeError('injected error after physical baseline query')
        return result
    monkeypatch.setattr(c,'pure_neural_generate_response',fail_after_real_query)
    anchor=_sha(c)
    value,receipt=gates._measure_retention(c,1.)
    assert len(seen)==2 and seen[1][1]>seen[0][1]
    assert value is None and not receipt['available']
    assert 'injected error' in receipt['reason']
    assert _sha(c)==anchor


def test_real_bpe_filler_count_preparation_is_reversible(tiny,monkeypatch):
    from ziwago.app import tokenizer
    c=configure(tiny,False)
    # A unique synthetic byte vocabulary lets the actual BPE worker encode
    # every generated character without needing production GPT-2 assets.
    # Decoder vocabulary remains the existing 32-ID fixture; only prompt
    # encoding uses real native BPE implementation.
    vocab={char:32+byte for byte,char in tokenizer._GPT2_BYTE_ENCODER.items()}
    monkeypatch.setattr(tokenizer,'_WORKER_VOCAB',vocab)
    monkeypatch.setattr(tokenizer,'_WORKER_MERGES',{})
    monkeypatch.setattr(tokenizer,'_WORKER_CACHE',{})
    del c.encode_text
    c._id_to_token_raw.update({tid:char for char,tid in vocab.items()})
    nonce=iter(['a1b2c3d4','e5f6a7b8','9012abcd'])
    monkeypatch.setattr(gates.secrets,'token_hex',lambda _n:next(nonce))
    original=c.pure_neural_generate_response;rows=[]
    def record(prompt,*args,**kwargs):
        start=_sha(c);cache_before=copy.deepcopy(tokenizer._WORKER_CACHE)
        r=original(prompt,*args,**kwargs)
        rows.append((start,_sha(c),cache_before,copy.deepcopy(tokenizer._WORKER_CACHE)))
        return r
    monkeypatch.setattr(c,'pure_neural_generate_response',record)
    anchor=_sha(c)
    score,detail=gates._measure_retention(c,1.)
    assert detail['available'] and len(rows)==4
    source,pretest,filler,after=rows
    assert filler[0]==source[1] and filler[2]==source[3]
    assert filler[2]!=pretest[3]
    # The actual presentation, not separate counting, populates new pieces.
    assert filler[3]!=filler[2] and detail['filler_tokens']>100
    assert _sha(c)==anchor and tokenizer._WORKER_CACHE=={}
