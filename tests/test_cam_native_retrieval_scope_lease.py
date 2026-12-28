"""Actual native DHT scope revocation, copied context and foreign access."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from unittest.mock import patch
import pytest

from tools.probes.cam_native_phase21 import MODULES,MODE,_build_forks
from tools.probes.cam_native_phase25 import KEYS,SPECS
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import VersionDeclaration,bind_native_versions,_SCOPE as version
from ziwago.research.cam_eligible_bucket import eligible_bucket_trial,_EXP as expansion
from ziwago.research.cam_source_availability import AvailabilityPolicy,source_availability_trial,_SCOPE as availability
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def test_actual_native_retrieval_scope_revoked_before_physical_or_dht_mutation():
    c,*_=_build_forks(1301)
    pairs=[TokenizedDialogPair("cam_scope_lease_fixture",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a,*_ in SPECS]
    dec=tuple(VersionDeclaration(rid,KEYS[k],None if rid=="b3" else a,start,end,"caller-fixture",supersedes)
              for q,a,k,rid,start,end,supersedes in SPECS)
    lineage=tuple((f"fact-{k}",i//2) for i,(_,_,k,*_) in enumerate(SPECS))
    initial=c.export_runtime_state();pin=data_sha256(initial);source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=pin,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=lineage,training_sha256=manifest,anchor_sha256=pin,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        trained=_identity(c);end=int(c.chemistry.tick)
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=trained,source_sha256=source,namespace="cam-scope-lease-actual",disposable=True)
        dht=index.owner.vsa_dht;cue=tuple(dht.episode_slot_codes[index.bindings[0].episode_id])
        def direct():return dht.retrieve_multiprobe(cue,ca1_mismatch=.25,top_k=3)
        ordinary=direct();assert _identity(c)==trained
        from ziwago.research.cam_eligible_bucket import prune_empty_bucket_scan_if_scoped
        assert prune_empty_bucket_scan_if_scoped(dht,None) is False
        empty={}
        for prune in (False,True):
            with eligible_bucket_trial(index,KEYS[0],valid_at=0,known_at=0,mode="expand",disposable=True,prune_empty=prune) as (decision,rs,ex):
                assert not decision["allowed_ids"]
                result=direct()
                empty[prune]=(result,rs,ex)
                if prune:
                    copied=copy_context()
                    with ThreadPoolExecutor(1) as pool:
                        with pytest.raises(RuntimeError,match="foreign"):
                            pool.submit(copied.run,direct).result(timeout=10)
        before,after=empty[False],empty[True]
        assert before[0]["inspected_records"]>0
        assert after[0]==dict(before[0],inspected_records=0,speedup_vs_flat_scan=None)
        assert before[2]==after[2] and after[1]==[dict(before[1][0],actual_inspected_records=0)]
        with pytest.raises(RuntimeError,match="Expired or foreign"):copied.run(direct)
        assert _identity(c)==trained and direct()==ordinary
        with c.evaluation_context(strict_content=True),eligible_bucket_trial(index,KEYS[0],valid_at=0,known_at=end,mode="expand",disposable=True) as (decision,receipts,exp),source_availability_trial(c,AvailabilityPolicy("epistemic_simplex",1.),disposable=True,observe_states=True) as cues:
            current=_identity(c);got=direct();assert set(got["top_episode_ids"])<=set(decision["allowed_ids"]) and len(receipts)==1
            assert _identity(c)==current
            stale=copy_context();states=[version.get(),expansion.get(),availability.get()]
            counts=(len(receipts),len(exp),len(cues))
            with ThreadPoolExecutor(1) as pool:
                for fn in (lambda:stale.run(direct),lambda:stale.run(c.step)):
                    with pytest.raises(RuntimeError,match="foreign|another or expired"):
                        pool.submit(fn).result(timeout=10)
            assert counts==(len(receipts),len(exp),len(cues)) and _identity(c)==current
        assert _identity(c)==trained
        assert all(set(s)=={"_lease"} and not s["_lease"].active and s["_lease"].execution==() for s in states)
        # The exact old ContextVar state may be copied, but it no longer
        # authorizes any DHT call, public physical tick or fresh evaluation.
        with patch.object(c.life,"tick",side_effect=AssertionError("stale physical tick entered")),\
             patch.object(c,"export_runtime_state",side_effect=AssertionError("stale snapshot entered")):
            for fn in (direct,c.step,lambda:c.pure_neural_generate_response("neurons sensory",max_tokens=1)):
                with pytest.raises(RuntimeError,match="Expired or foreign"):stale.run(fn)
            def enter():
                with c.evaluation_context():pass
            with pytest.raises(RuntimeError,match="Expired or foreign"):stale.run(enter)
        assert _identity(c)==trained and direct()==ordinary
    finally:
        c.load_runtime_state(initial,remove_missing_attributes=True);assert _identity(c)==pin
