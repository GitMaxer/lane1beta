"""Actual tiny native integrated trainer, fixture tokenizer; BPE source probe separate."""
from dataclasses import replace
import pytest
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import SourceFact,observe_source_fact
from tools.probes.deep_research_v_native_continual import make_core

KEY=("sample","relation","test")

def fact(answer=" dax",**kwargs):
    return SourceFact(**dict(key=KEY,source="fixture",url="https://example.test/source",publication="2026-01-01",
                             valid_from=1,prompt="cue0 cue0",answer=answer,**kwargs))

def fixture():
    c=make_core(591)
    h=c.life.hippo.episodic;d=h.vsa_dht
    w=VersionedExactDHT(d,scope="a"*64,quiescent=True)
    j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True)
    return c,h,d,w,j

def obs(c,w,j,f,**kw):
    return observe_source_fact(c,w,j,f,expected_head=j.head,expected_revision=w.revision,disposable=True,**kw)


def test_native_terminal_receipt_actual_storage_and_versioned_correction():
    c,h,d,w,j=fixture()
    old=fact()
    a=obs(c,w,j,old)
    assert a["physical_ticks"]>0 and a["terminal_tick"]==a["row"].binding.observed_tick
    assert a["terminal_receipt"]["target_token_id"]==c.eos_token_id
    assert a["row"].value_sha256==data_sha256(tuple(c.encode_text(old.answer))+(c.eos_token_id,))
    assert a["terminal_receipt"]["cue_source"]=="mesh_presented_input"
    assert "store_episode" not in vars(c.life.hippo)
    assert len(h.episodes)==len(d.episodes_vsa)==1
    newer=replace(old,answer=" wug",valid_from=2)
    b=obs(c,w,j,newer,previous=a["row"].version_sha256)
    assert len(h.episodes)==len(d.episodes_vsa)==2 and b["row"].claim.native_episode_id!=a["row"].claim.native_episode_id
    assert b["row"].value_sha256==data_sha256(tuple(c.encode_text(newer.answer))+(c.eos_token_id,))
    assert j.project(KEY,valid_at=2,known_at=1,expected_head=j.head).versions==(a["row"].version_sha256,)
    assert j.project(KEY,valid_at=2,known_at=2,expected_head=j.head).versions==(b["row"].version_sha256,)
    p=j.qualify(KEY,b["query"],b["receipt"],valid_at=2,expected_head=j.head,expected_revision=w.revision)
    assert p.status=="eligible_agreement" and p.eligible_ids==(b["row"].claim.native_episode_id,)
    assert not p.execution_permitted


def test_preflight_invalid_predecessor_duplicate_or_foreign_journal_no_tick():
    c,h,d,w,j=fixture();f=fact();before=c.chemistry.tick
    def digest():return data_sha256(export_runtime_tree(h))
    original=digest()
    with pytest.raises(ValueError,match="predecessor"):obs(c,w,j,f,previous="b"*64)
    assert c.chemistry.tick==before and digest()==original and not j.rows
    c2,h2,d2,w2,j2=fixture()
    with pytest.raises(ValueError):observe_source_fact(c,w,j2,f,expected_head=j2.head,expected_revision=w.revision,disposable=True)
    assert c.chemistry.tick==before and digest()==original and "store_episode" not in vars(c.life.hippo)
    a=obs(c,w,j,f);t=c.chemistry.tick;state=digest()
    with pytest.raises(ValueError,match="duplicate"):obs(c,w,j,f,previous=a["row"].version_sha256)
    assert c.chemistry.tick==t and digest()==state and len(j.rows)==1


def test_source_fact_schema_and_non_disposable_rejection():
    c,h,d,w,j=fixture()
    for changes in ({"publication":"2026-02-31"},{"source":""},{"url":"file:///tmp/x"},{"prompt":""},{"valid_from":True}):
        with pytest.raises(ValueError):replace(fact(),**changes)
    with pytest.raises(ValueError,match="scope"):observe_source_fact(c,w,j,fact(),expected_head=j.head,expected_revision=w.revision,disposable=False)
    assert c.chemistry.tick==0 and len(j.rows)==0


def test_training_recovery_requires_joint_stock_scope_and_bounded_windows():
    c,h,d,w,j=fixture()
    for windows,modules in [(True,("hippocampus","spiking")),(3,("hippocampus","spiking")),(1,("hippocampus",))]:
        with pytest.raises(ValueError,match="scope"):
            observe_source_fact(c,w,j,fact(),expected_head=j.head,expected_revision=w.revision,
                                recovery_windows=windows,modules=modules,disposable=True)
    assert c.chemistry.tick==0 and not j.rows and "store_episode" not in vars(c.life.hippo)

def test_explicit_consistent_query_transport_actual_terminal_and_refusal():
    c,h,d,w,j=fixture()
    with pytest.raises(ValueError,match="scope"):obs(c,w,j,fact(),query_mode="unrecognized")
    assert c.chemistry.tick==0 and not j.rows
    r=obs(c,w,j,fact(),query_mode="consistent")
    assert r["declared_training_query_mode"]=="consistent" and r["physical_ticks"]>0
    assert r["terminal_receipt"]["cue_source"]=="mesh_presented_input"
    assert len(h.episodes)==len(d.episodes_vsa)==1

def test_phase_query_source_scope_requires_valid_training_calibration():
    c,h,d,w,j=fixture()
    with pytest.raises(ValueError,match="phase calibration"):obs(c,w,j,fact(),query_mode="phase")
    assert c.chemistry.tick==0 and not j.rows
