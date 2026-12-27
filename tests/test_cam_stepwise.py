import copy
import pytest
from test_trace_first_trainer import tiny
from ziwago.organism.native_replay_capture import NativeReplayCase
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.cam_stepwise import capture_cam_source_pairs


def test_exact_shared_target_receipts_native(tiny,tmp_path):
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    path=tmp_path/'anchor.pt';anchor=save_trace_anchor(tiny,path);before=data_sha256(tiny.export_runtime_state())
    cases=[NativeReplayCase('fixture','family-a','Which neuron','neurons',('neurons',))]
    kw=dict(anchor_path=path,anchor_receipt=anchor,disposable=True,max_positions=3,max_physical_ticks=256,max_seconds=60.)
    r=capture_cam_source_pairs(tiny,cases,**kw)
    assert r['anchor_restored'] and r['positions']==2 and r['attempted_arm_count']==10
    assert r['scored_pair_count']+r['unscored_pair_count']==8
    for a in r['attempts']:
        assert len({row['pretarget_state_id'] for row in a['arms'].values()})==1
        assert all(row['snapshot_restored'] for row in a['arms'].values())
        assert a['arms']['on']['interventions']['cue_interventions']==0
        assert all(a['arms'][s]['interventions']['cue_interventions']>0 for s in ('readout','episodic','tdr','ca3'))
    for row in r['source_reliability_pairs']:
        assert row['capture']['on_restored_state_id']==row['capture']['off_restored_state_id']==row['pretarget_state_id']
        assert row['capture']['on_eventful'] and row['capture']['off_eventful']
    assert not r['release_permitted'] and r['runtime_sha256']==before and data_sha256(tiny.export_runtime_state())==before
    with pytest.raises(TimeoutError):capture_cam_source_pairs(tiny,cases,**{**kw,'max_physical_ticks':1})
    assert data_sha256(tiny.export_runtime_state())==before


def test_accepted_synthetic_calibration_scope_uses_only_pretarget_observations():
    """Wiring check on synthetic labels; not a native accepted calibrator."""
    from types import SimpleNamespace
    from test_cam_calibration import _rows,_fit,_features,ANCHOR,SOURCES
    from ziwago.research.cam_policy import CAMPolicy,_evaluation_trial,current_cue_policy
    model=_fit(_rows());core=SimpleNamespace(_evaluation_depth=0,life=None)
    assert model.accepted_sources==SOURCES
    d={s:_features(False,source=s) for s in SOURCES};norms={s:1. for s in SOURCES}
    with pytest.raises(ValueError,match='exact receiver'):
        with _evaluation_trial(core,CAMPolicy(),_calibration_model=model,_calibration_anchor='b'*64):pass
    with _evaluation_trial(core,CAMPolicy(),_calibration_model=model,_calibration_anchor=ANCHOR) as ledger:
        core._evaluation_depth=1
        p=current_cue_policy(core,cortical_learning=False,include_auxiliary_heads=False,source_score_diagnostics=d,context_norms=norms,position=0)
        assert p is not None and 0<=p.readout_gain<.2
        assert ledger['calibrated_positions']==ledger['calibration_attenuated_positions']==1
        with pytest.raises(RuntimeError,match='teaching'):
            current_cue_policy(core,cortical_learning=True,include_auxiliary_heads=False,source_score_diagnostics=d,context_norms=norms,position=0)
    assert current_cue_policy(core,cortical_learning=False,include_auxiliary_heads=False) is None
