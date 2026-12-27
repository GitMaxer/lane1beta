"""Phase V native physical settlement and fast-state counterfactual contracts."""
from dataclasses import replace

import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha
from ziwago.research.cam_quiet import (QuietPolicy,FAST_FIELDS,physiology,protected_witness,
    settle_quiet,capture_fast_state,swap_observed_fast_state)
from ziwago.organism.trainer_handoff import data_sha256


@pytest.mark.parametrize('ticks,threshold',[(-1,None),(33,None),(True,None),(2,True),(2,1.1),(2,float('nan'))])
def test_invalid_quiet_policy(ticks,threshold):
    with pytest.raises(ValueError):QuietPolicy(ticks,threshold)


def test_quiet_requires_outer_read_only_and_preserves_receiver(tiny):
    c=configure(tiny,False);before=sha(c)
    with pytest.raises(ValueError,match='read-only'):settle_quiet(c,QuietPolicy(1))
    assert sha(c)==before
    with c.evaluation_context(strict_content=True):
        inner=sha(c);r=settle_quiet(c,QuietPolicy(0));assert sha(c)==inner
        assert r['physical_ticks']==0 and r['rows']==[] and r['before']==r['after']
        assert r['protected_owners_unchanged'] and r['decoder_steps_unchanged']
        assert not r['neural_silence_assumed']
    assert sha(c)==before


def test_real_quiet_ticks_advance_native_clock_without_decoder_or_memory_write(tiny):
    c=configure(tiny,False);before=sha(c);tick=c.chemistry.tick
    with c.evaluation_context(strict_content=True):
        witness=protected_witness(c);r=settle_quiet(c,QuietPolicy(2));assert r['physical_ticks']==2
        assert [x['frame']['tick_id'] for x in r['rows']]==[tick+1,tick+2]
        assert c.moe_cortex.global_clock_tick==c.chemistry.tick==tick+2
        assert protected_witness(c)==witness
        assert r['decoder_steps_unchanged'] and r['zero_external_sensory']
        assert all(x['frame']['fresh_winners']+x['frame']['recurrent_winners']+x['frame']['silent_cells']>0 for x in r['rows'])
    assert sha(c)==before


def test_adaptive_readiness_is_bounded_and_not_language_success(tiny):
    c=configure(tiny,False)
    for col in c.moe_cortex.columns:col.pyr.refr.zero_()
    before=sha(c)
    with c.evaluation_context(strict_content=True):
        r=settle_quiet(c,QuietPolicy(8,.1));assert r['physical_ticks']==0 and r['status']=='refractory_criterion_met'
        assert r['criterion_is_not_language_acceptance']
    assert sha(c)==before
    for col in c.moe_cortex.columns:col.pyr.refr.fill_(100)
    before=sha(c)
    with c.evaluation_context(strict_content=True):
        r=settle_quiet(c,QuietPolicy(1,.1));assert r['physical_ticks']==1 and r['status']=='cap_exhausted_without_readiness'
    assert sha(c)==before


def test_actual_observed_state_swap_exact_other_runtime_and_rollback(tiny):
    c=configure(tiny,False);before=sha(c)
    with c.evaluation_context(strict_content=True):
        initial=capture_fast_state(c);r=settle_quiet(c,QuietPolicy(1));donor=capture_fast_state(c)
    assert sha(c)==before
    with c.evaluation_context(strict_content=True):
        r=swap_observed_fast_state(c,donor,('refr',));assert r['all_other_runtime_bytes_equal'] and r['physical_ticks']==0
        got=capture_fast_state(c)
        for a,b,o in zip(got,donor,initial,strict=True):
            assert data_sha256(a[0])==data_sha256(b[0]) and data_sha256(a[1:])==data_sha256(o[1:])
    assert sha(c)==before


def test_bad_donor_rejected_before_mutating_actual_receiver(tiny):
    c=configure(tiny,False);before=sha(c)
    with c.evaluation_context(strict_content=True):
        inner=sha(c);donor=list(capture_fast_state(c));x=list(donor[0]);x[0]=torch.zeros(1);donor[0]=tuple(x)
        with pytest.raises(ValueError,match='geometry'):swap_observed_fast_state(c,donor,('refr',))
        assert sha(c)==inner
        with pytest.raises(ValueError):swap_observed_fast_state(c,donor,('theta_base',))
        assert sha(c)==inner
    assert sha(c)==before


def test_quiet_corrupt_actual_frame_rejected_and_outer_transaction_restores(tiny,monkeypatch):
    c=configure(tiny,False);original=c.life.tick
    def malformed(*a,**kw):
        out=original(*a,**kw);out.zone_event_frames=(replace(out.zone_event_frames[0],mesh_final_source=None),);return out
    monkeypatch.setattr(c.life,'tick',malformed);before=sha(c)
    with pytest.raises(ValueError,match='Malformed real quiet tick'):
        with c.evaluation_context(strict_content=True):settle_quiet(c,QuietPolicy(1))
    assert sha(c)==before


def test_real_one_seed_bidirectional_quiet_frontier():
    from tools.probes.cam_native_phase5 import run_phase5
    r=run_phase5(17,fixed_ticks=(0,1),training_arms=('active',))
    f=r['arms']['active']['frontier'];assert f['anchor_restored'] and r['initial_restored'] and f['release_permitted'] is False
    assert len(f['arms'])==11 and f['donor_sha256'] and f['physical_donor_receipt_sha256']
    for name,a in f['arms'].items():
        assert a['prepared_restored'] and a['settlement']['protected_owners_unchanged']
        if a['counterfactual']:
            assert a['counterfactual']['all_other_runtime_bytes_equal'] and a['counterfactual']['physical_ticks']==0
        if name.startswith('cw1_'):
            assert a['settlement']['physical_ticks']==1
        assert sum(a['summary']['eos']['unconditional_outcomes'].values())==4
        assert a['summary']['modeled_per_request_ticks']==a['summary']['free_ticks']+4*a['summary']['settlement_ticks']
