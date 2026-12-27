"""Public trace assembly must not invent physical tick observations."""
from dataclasses import replace
from types import SimpleNamespace
import json
import random

import numpy as np
import pytest
import torch

from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.trace_capture import (
    capture_native_observations, observations_to_frozen_replay,
)
from ziwago.cortex.trace_frozen_replay import _prepare, _payload
from ziwago.organism.trainer_handoff import data_sha256


def native_capture():
    """Two genuine owner ticks: positive zonal event then refractory silence."""
    random.seed(19); np.random.seed(19); torch.manual_seed(19)
    m=SparselyGatedCorticalMoE(2,128,64,seed=19)
    for col in m.columns:
        col.pyr.cfg.stochastic=False; col.pyr.cfg.c_m=.1
        col.w_ff.w_slow.fill_(5); col.w_ff.w_fast.zero_()
        col.w_ff.mask.fill_(True); col.w_ff.enable_block_sparse=False
    l=CoincidenceLanguageLoop(m); l.learning_enabled=False
    first=m.step(torch.ones(64)*.1,route_lock_ids=[0,1],learn=False)
    for col in m.columns: col.pyr.refr.fill_(100)
    second=m.step(torch.ones(64)*.1,route_lock_ids=[0,1],learn=False)
    frames=tuple(first.zone_event_frames+second.zone_event_frames)
    assert (frames[0].mesh_final_source>=0).any()
    assert not (frames[1].mesh_final_source>=0).any()
    out=SimpleNamespace(language_onset=True,zone_event_frames=frames)
    with capture_native_observations(l) as cap:
        l.cortical_features(out)
        l.cortical_features(SimpleNamespace(language_onset=False,zone_event_frames=(frames[1],)))
    a,b=cap.observations
    assert a.tick_ids==(1,2) and a.winning==a.grounded==(True,False) and a.eventful
    assert b.tick_ids==(2,) and b.winning==b.grounded==(False,) and not b.eventful
    l.token_to_col={2:0,3:1}
    return m,l,a,b


def assemble(rows):
    return observations_to_frozen_replay(rows,case_ids=tuple(str(i) for i in range(len(rows))),
        family_ids=('family',)*len(rows), targets=torch.arange(2,2+len(rows),dtype=torch.long))


@pytest.mark.parametrize('bad', [
    {'winning':(True,), 'grounded':(True,)},  # broadcast turns silent tick into winner
    {'winning':(True,), 'grounded':(True,True)},
    {'winning':(True,False), 'grounded':(True,)},
    {'tick_ids':(1.0,2.0)},
    {'tick_ids':(1,2.5)},
    {'winning':(1,0),'grounded':(1,0)},
    {'winning':(True,False),'grounded':(True,True)},
    {'eventful':1},
    {'tick_ids':[1,2]},
])
def test_public_assembly_rejects_noncanonical_evidence(bad):
    m,l,a,_=native_capture()
    before=data_sha256(m.export_state_dict())
    with pytest.raises(ValueError,match='physical tick|Physical tick'):
        assemble((replace(a,**bad),))
    assert data_sha256(m.export_state_dict())==before


def test_native_ragged_assembly_is_exact_and_state_neutral():
    m,l,a,b=native_capture()
    before=data_sha256(m.export_state_dict())
    batch=assemble((a,b))
    assert batch.tick_ids.tolist()==[[1,2],[2,-1]]
    assert batch.winning.tolist()==batch.grounded.tolist()==[[True,False],[False,False]]
    assert batch.role.eventful.tolist()==[True,False]
    read, labels, events, *_ = _prepare(batch,l,'cpu')
    assert labels.tolist()==[0,1] and events.tolist()==[True,False]
    assert data_sha256(m.export_state_dict())==before
    assert read.shape==(2,516)


def parity_receipt():
    m,l,a,b=native_capture()
    state=data_sha256(m.export_state_dict()); batch=assemble((a,b))
    prepared=_prepare(batch,l,'cpu')
    assert state==data_sha256(m.export_state_dict())
    return dict(owner_sha=state,batch_sha=data_sha256(_payload(batch)),
                prepared_sha=data_sha256(prepared),
                ticks=batch.tick_ids.tolist(),winning=batch.winning.tolist(),
                grounded=batch.grounded.tolist(),eventful=batch.role.eventful.tolist())


if __name__=='__main__':
    print(json.dumps(parity_receipt(),sort_keys=True))


@pytest.mark.parametrize('dtype,value', [(torch.float32,1.e38),(torch.float64,1.e308)])
@pytest.mark.parametrize('cache', [0,64*1024*1024])
def test_score_finite_row_nll_has_finite_aggregate(dtype,value,cache):
    from ziwago.cognition.language.sll_bulk_objective import score_full_vocab
    from ziwago.cognition.language.trace_role_geometry import raw_scaled_metrics
    x=torch.ones(8,1,dtype=dtype);w=torch.tensor([[0.,value]],dtype=dtype)
    y=torch.zeros(8,dtype=torch.long)
    exact=float(w[0,1])
    score=score_full_vocab(x,w,y,chunk=2)
    raw=raw_scaled_metrics(x,w,y,chunk=2,rank_cache_bytes=cache)
    assert score['mean_nll']==pytest.approx(exact)
    assert score['correct']==raw['correct']==0
    assert raw['mean_rank_eventful']==2
    for name in ('mean_nll','mean_scaled_nll','raw_nll_eventful','scaled_nll_eventful'):
        assert raw[name]==pytest.approx(exact)
    assert raw['mean_margin_eventful']==pytest.approx(-exact)
