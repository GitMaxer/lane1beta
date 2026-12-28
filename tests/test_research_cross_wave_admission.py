"""Cross-wave admission smoke on the same tiny native owner, not G3."""
import torch
import pytest
from tools.probes.deep_research_v_successor_map import fixture
from tools.probes.deep_research_v_native_continual import make_core,cases_for
from ziwago.research.successor_map import fit_successor_map,predict_successor
from ziwago.research.native_revision import append_native_revision,owner_sha256
from ziwago.research.versioned_sleep import run_native_sleep_window
from ziwago.research.reuse_prefill import compare_capture_paths
from ziwago.organism.trainer_handoff import data_sha256


def test_native_revision_sleep_prediction_and_capture_same_owner():
    owner,journal,tr,train=fixture(401,'permutation',train=4,test=1)
    core=make_core(401);core.life.hippo=owner
    for token in range(100,111):core.dendritic_plateau_readout._ensure_token_col(token)
    model=fit_successor_map(owner,journal,train_lineages=train,valid_at=0,known_at=1);sha=model.sha256();t=tr[-1]
    rec=owner.verify(t['ecs'][0],dg=t['dgs'][0],ca3=t['qs'][0][None])['recalled_episode_ids']
    args=dict(expected_model_sha256=sha,source_key=t['keys'][0],source_recalled=rec,arm='ridge')
    before=predict_successor(owner,journal,model,**args);assert before['status']=='feature_proposal'
    w=core.spiking_language_loop.w_projector.clone();r=run_native_sleep_window(core,journal,valid_at=0,known_at=1,policy='current_seeded')
    assert r['writer_calls']>0 and r['protected_weights_unchanged'] and torch.equal(w,core.spiking_language_loop.w_projector)
    journal.validate_owner(owner)
    rec_after=owner.verify(t['ecs'][0],dg=t['dgs'][0],ca3=t['qs'][0][None])['recalled_episode_ids']
    after=predict_successor(owner,journal,model,**(args|{'source_recalled':rec_after}))
    assert data_sha256(before)==data_sha256(after)
    # A real revision changes the journal attestation. It must not be used by
    # the old fitted map without an explicit new fit/admission, even when the
    # old bindings remain historically available.
    j2,_=append_native_revision(owner,journal,expected_journal_sha256=journal.sha256(),expected_owner_sha256=owner_sha256(owner),
        semantic_key=t['keys'][0],version_id='revised-source',valid_from=1,valid_to=None,recorded_at=2,supersedes=f"{t['i']}:0",
        ec=t['ecs'][0],dg=t['dgs'][0],ca3=t['qs'][0][None],context=torch.zeros(32),
        language_payload={'query':t['qs'][0],'target_ids':[110],'key':'new-revision'},
        chronology=dict(source_sha256='e'*64,trajectory_id='revision',step=0,tick=50,previous_tick=None))
    with pytest.raises(ValueError,match='stale successor'):predict_successor(owner,j2,model,**args)
    j2.validate_owner(owner)
    # V.14 acquisition must still be exact on the post-replay, post-revision
    # tiny receiver. No G3 or persistent user checkpoint involved.
    snapshot=data_sha256(core.export_runtime_state())
    _,_,capture=compare_capture_paths(core,cases_for(401)['old']['train'][0])
    assert capture['exact_trajectory'] and data_sha256(core.export_runtime_state())==snapshot
