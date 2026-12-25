import copy
import pytest
from test_trace_first_trainer import tiny
from ziwago.organism.native_replay_capture import NativeReplayCase
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.evaluation.matched_f0_native_pilot import run_matched_f0_native_pilot,matched_cases_sha256
from ziwago.cortex.trace_frozen_replay import FrozenReplayConfig


def test_actual_matched_native_pilot(tiny,tmp_path):
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2;tiny.enable_integrated_organism(cfg)
    p=tmp_path/'anchor.pt';anchor=save_trace_anchor(tiny,p)
    t=[NativeReplayCase('train','A','What neurons','neurons integrate',('neurons integrate',))]
    d=[NativeReplayCase('dev','B','What sensory','sensory signals',('sensory signals',))]
    before=export_native_bundle(tiny)['export_sha256']
    opts=dict(expected_cases_sha256=matched_cases_sha256(t,d),anchor_path=p,anchor_receipt=anchor,
              config=FrozenReplayConfig(max_train_positions=8,max_dev_positions=8,batch_size=2,chunk=16,max_seconds=60.,lr=.03),
              max_tokens=4,disposable=True, max_capture_seconds=120.,max_eval_seconds=120.)
    r,candidates=run_matched_f0_native_pilot(tiny,t,d,**opts)
    assert r['status']=='NOT_ACCEPTED' and not r['release_permitted'] and not r['reserve_evaluated']
    assert set(r['native'])=={'no_op','f0_off','f0_on'}
    assert all(x['rollback_verified'] and x['free']['case_count']==1 for x in r['native'].values())
    assert r['fit']['f0_off']['attempted_positions']==r['fit']['f0_on']['attempted_positions']==3
    assert r['capture']['train']['structural_destination_support_checked']
    assert export_native_bundle(tiny)['export_sha256']==before
    assert candidates['f0_off']['source_export_sha256']==candidates['f0_on']['source_export_sha256']
    bad={**opts,'expected_cases_sha256':'0'*64}
    with pytest.raises(ValueError,match='inventory digest'):run_matched_f0_native_pilot(tiny,t,d,**bad)
