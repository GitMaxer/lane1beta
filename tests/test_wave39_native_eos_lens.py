"""Actual tiny CPU capture control, no G3 or trainer changes."""
import copy
import torch

from test_trace_first_trainer import tiny
from ziwago.organism.native_replay_capture import NativeReplayCase,capture_native_replay_cases
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from tools.probes.eos_lens_separability import diagnose_native_eos_lens


def test_native_eos_lens_actual_capture_uses_event_coverage_and_restores(tiny,tmp_path):
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    a=NativeReplayCase('a','scene','Which noun','neurons',('neurons',))
    b=NativeReplayCase('b','scene','Which noun','sensory',('sensory',))
    path=tmp_path/'anchor.pt';anchor=save_trace_anchor(tiny,path)
    before=export_native_bundle(tiny)['export_sha256']
    batch,receipt=capture_native_replay_cases(tiny,[a,b],anchor_path=path,anchor_receipt=anchor,
        capture_zones=True,verify_destination_support=True,disposable=True,max_positions=8,max_seconds=60.)
    out=diagnose_native_eos_lens(tiny,batch,[a,b],receipt,anchor_path=path,anchor_receipt=anchor,
         column_norm_cap=1.0001,required_margin=.05,iterations=8,chunk=8)
    expected_stop=int((batch.role.eventful&(batch.targets==tiny.eos_token_id)).sum())
    expected_cont=int((batch.role.eventful&(batch.targets!=tiny.eos_token_id)).sum())
    print('actual native EOS lens', 'eventful stops', expected_stop,'onsets/continue',expected_cont,
          'physical ticks',receipt['physical_ticks_including_prefill'],out['status'])
    assert out['observed_stop']==expected_stop and out['observed_continue']==expected_cont
    if not expected_stop or not expected_cont:
        assert out['status']=='INSUFFICIENT_OBSERVED_STOP_OR_CONTINUE'
        assert out['lens'] is None
    assert out['source_restored'] and out['actual_native_ticks']==0 and not out['release_permitted']
    assert export_native_bundle(tiny)['export_sha256']==before
