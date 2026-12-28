"""Explicit observed native trajectory scope; no legacy retro-attestation."""
import pytest
from tools.probes.cam_native_phase21 import run
from ziwago.research.cam_episode_chronology import (episode_chronology_trial,observe_query_address_if_scoped,
    chronology_for_store_if_scoped,finish_chronology_store_if_scoped)


def test_default_hooks_are_inert():
    core=object()
    assert observe_query_address_if_scoped(core,0,None,None) is None
    assert chronology_for_store_if_scoped(core,None,None,None,None,None) is None
    assert finish_chronology_store_if_scoped(core,False) is None


def test_reject_unowned_scope():
    with pytest.raises(ValueError):
        with episode_chronology_trial(object(),train_pairs=[],declarations=(),training_sha256='0'*64,
                                    anchor_sha256='1'*64,source_sha256='2'*64,disposable=True):pass


def test_actual_native_trajectory_and_cloned_swr():
    r=run(17)
    assert r['baseline']['attested']==0
    assert len(r['chronology'])==8 and all(x['stored'] for x in r['chronology'])
    assert len(r['resident_chronology'])==8 and all(x is not None for x in r['resident_chronology'])
    assert r['preflight']['attested_bank_pairs']==6 and sum(w['report']['accepted'] for w in r['replay_clone_reports'])==12
    assert not r['flat_swr_executed']
