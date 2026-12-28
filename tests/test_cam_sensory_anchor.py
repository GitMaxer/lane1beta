"""Actual sensory ownership, native physical write/read and fail-closed eviction."""
import copy
import torch
import pytest

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_write_trial,sensory_read_trial
from ziwago.organism.trainer_handoff import data_sha256


def build():
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128,ca3_steps=6),seed=229)
    q=torch.randn(8,32,generator=torch.Generator().manual_seed(7))
    with sensory_write_trial(h,namespace="test",count=8,disposable=True) as rows:
        for x in q:
            h.step(x,ach=.8,adenosine=0.,learn=True);h.reset_ca3_sequence()
    return h,q,rows


def test_observed_write_and_actual_native_sensory_completion():
    h,q,rows=build()
    assert h.tick_n==h.n_stored==len(h.episodes)==len(h.cam_sensory_anchors)==8
    for i,r in enumerate(rows):
        entry=h.cam_sensory_anchors[r["eid"]]
        assert torch.equal(entry["input"],q[i]) and data_sha256(h.episodes[i])==entry["row_sha256"]
        assert r["tick"]==i+1 and r["anchor_bytes"]==128
    p=SensoryPolicy("raw_scan",.75,.1);weights=data_sha256([h.w_ca3,h.w_ca3_seq,h.episodes,h.cam_sensory_anchors])
    with sensory_read_trial(h,p,disposable=True) as read:
        result=h.step(q[0]+.25*torch.randn(32,generator=torch.Generator().manual_seed(9)),ach=.8,adenosine=0.,learn=False)
        tick=h.tick_n
        with pytest.raises(RuntimeError,match="forbids learning"):
            h.step(q[1],ach=.8,adenosine=0.,learn=True)
        assert h.tick_n==tick
    assert read[-1]["source"]=="attested_sensory_episode" and read[-1]["chosen_eid"]==rows[0]["eid"]
    assert torch.equal(result.ca3.flatten(),(h._binarize(h.episodes[0][2])>0).float())
    assert data_sha256([h.w_ca3,h.w_ca3_seq,h.episodes,h.cam_sensory_anchors])==weights


def test_evicted_sensory_address_never_reconstructed_or_admitted():
    h,q,rows=build();eid=rows[0]["eid"]
    h.vsa_dht._evict_episode(eid)
    assert eid not in h.vsa_dht.episodes_vsa and eid in h.cam_sensory_anchors
    with sensory_read_trial(h,SensoryPolicy("raw_scan",.75,.1),disposable=True) as reads:
        h.step(q[0],ach=.8,adenosine=0.,learn=False)
    assert reads[-1]["chosen_eid"]!=eid and eid not in reads[-1]["eligible_ids"]
    assert any(r["eid"]==str(eid) and "stale_dht_address" in r["reason"] for r in reads[-1]["rejected"])
    assert eid not in h.vsa_dht.episodes_vsa


def test_no_scope_native_no_sensory_memory_and_invalid_read_preflight():
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128),seed=7)
    h.step(torch.ones(32),ach=.8,adenosine=0.,learn=True)
    assert not hasattr(h,"cam_sensory_anchors") and not h.episodes
    with pytest.raises(ValueError):
        with sensory_read_trial(h,SensoryPolicy(),disposable=True):pass
