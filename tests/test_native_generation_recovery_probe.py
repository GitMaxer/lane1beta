"""Independently observe real recovery windows without changing native decoding."""
import copy

import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure, sha, CASE
from ziwago.evaluation.native_generation_probe import GenerationCase, run_native_generation_probe


def owner(tiny, *, full, eventful):
    c=configure(tiny,eventful)
    c.life.cfg.language_full_window=full
    return c


@pytest.mark.parametrize('full',[False,True])
def test_actual_silent_recovery_physical_inventory_vs_decoder_suffix(tiny,full):
    c=owner(tiny,full=full,eventful=False)
    before=sha(c)
    result=run_native_generation_probe(c,[CASE],max_tokens=2,mesh_recovery_extra_windows=2)
    row=result['rows'][0];rec=row['raw_decisions'][0]['physical_observation'];windows=rec['recovery_windows']
    assert row['finish_reason']=='no_mesh_event' and not row['completed_correct']
    assert row['eventless_decisions']==1 and len(windows)==3
    assert all(not w['final_zonal_event'] and w['observed_mask_count']>0 for w in windows)
    actual=list(range(rec['tick_before']+1,rec['tick_after']+1))
    assert rec['physical_frame_ticks']==actual
    assert rec['frame_ticks']==(actual if full else windows[-1]['frame_ticks'])
    assert len(rec['frame_ticks'])<len(actual) if not full else len(rec['frame_ticks'])==len(actual)
    assert row['observed_distribution_ticks']==len(actual)
    assert row['declared_recovery']['extra_windows_used']==2
    assert row['declared_recovery']['extra_ticks_used']==sum(w['actual_ticks'] for w in windows[1:])
    assert row['physical_ticks']==row['observed_prefill_ticks']+len(actual)+row['observed_between_distribution_ticks']+row['observed_post_distribution_ticks']
    assert sha(c)==before and 'present' not in vars(c.life) and '_language_token_distribution' not in vars(c)
    later=run_native_generation_probe(c,[CASE],max_tokens=2,mesh_recovery_extra_windows=2)['rows'][0]
    assert row==later and sha(c)==before


@pytest.mark.parametrize('release',[False,True])
@pytest.mark.parametrize('full',[False,True])
def test_actual_eventful_recovery_stops_at_first_observed_event(tiny,release,full):
    c=owner(tiny,full=full,eventful=True)
    before=sha(c)
    row=run_native_generation_probe(c,[CASE],max_tokens=2,mesh_recovery_extra_windows=2,release_adaptation=release)['rows'][0]
    assert row['eventless_decisions']==0 and row['native_surface_verified']
    assert row['declared_release_adaptation'] is release
    extra_windows=extra_ticks=0
    for r in row['raw_decisions']:
        o=r['physical_observation']; w=o['recovery_windows']
        assert w[-1]['final_zonal_event'] and not any(q['final_zonal_event'] for q in w[:-1])
        assert o['frame_ticks']==(o['physical_frame_ticks'] if full else w[-1]['frame_ticks'])
        extra_windows+=len(w)-1;extra_ticks+=sum(q['actual_ticks'] for q in w[1:])
    assert row['declared_recovery']==dict(enabled=True,executed=bool(extra_windows),extra_windows_per_silent_token_cap=2,
                                          extra_windows_used=extra_windows,extra_ticks_used=extra_ticks)
    if full: assert extra_windows==0
    else: assert extra_windows>0  # actual initial silent windows recover to eventful ones
    assert sha(c)==before


def test_release_only_does_not_invent_recovery(tiny):
    c=owner(tiny,full=True,eventful=True);before=sha(c)
    row=run_native_generation_probe(c,[CASE],max_tokens=1,release_adaptation=True)['rows'][0]
    assert row['declared_release_adaptation'] is True
    assert row['declared_recovery']['executed'] is False
    assert 'recovery_windows' not in row['raw_decisions'][0]['physical_observation']
    assert sha(c)==before


@pytest.mark.parametrize('bad',['extra_windows','extra_ticks','enabled','executed','cap','ledger_suffix','release'])
def test_forged_returned_recovery_policy_refused_exact_rollback(tiny,monkeypatch,bad):
    c=owner(tiny,full=False,eventful=False);original=c.pure_neural_generate_response
    calls=[]
    def altered(*a,**kw):
        result=original(*a,**kw);calls.append(True);d=result['mesh_recovery']
        if bad=='extra_windows':d['extra_windows_used']=1
        elif bad=='extra_ticks':d['extra_ticks_used']+=1
        elif bad=='enabled':d['enabled']=False
        elif bad=='executed':d['executed']=False
        elif bad=='cap':d['extra_windows_per_silent_token_cap']=True
        elif bad=='ledger_suffix':result['token_evidence_trace'][0]['mesh_event_frames'][0]['tick_id']-=1
        elif bad=='release':result['cortical_fast_adaptation_release']['applied']=True
        return result
    monkeypatch.setattr(c,'pure_neural_generate_response',altered);before=sha(c)
    with pytest.raises(ValueError):
        run_native_generation_probe(c,[CASE],max_tokens=2,mesh_recovery_extra_windows=2)
    assert calls==[True] and sha(c)==before
    assert 'present' not in vars(c.life) and '_language_token_distribution' not in vars(c)


@pytest.mark.parametrize('bad',['counts','duplicate_frame','copy_frame'])
def test_tampered_distribution_recovery_windows_rejected(tiny,monkeypatch,bad):
    c=owner(tiny,full=True,eventful=False);original=c._language_token_distribution
    calls=[]
    def altered(*a,**kw):
        t,l,out,l5=original(*a,**kw);calls.append(True)
        if bad=='counts':out.dwell_telemetry['recovery_total_ticks']+=1
        elif bad=='duplicate_frame':out.zone_event_frames=out.zone_event_frames[:-1]+(out.zone_event_frames[-2],)
        elif bad=='copy_frame':out.zone_event_frames=(copy.copy(out.zone_event_frames[0]),)+out.zone_event_frames[1:]
        return t,l,out,l5
    monkeypatch.setattr(c,'_language_token_distribution',altered);before=sha(c)
    with pytest.raises(ValueError):run_native_generation_probe(c,[CASE],max_tokens=1,mesh_recovery_extra_windows=1)
    assert calls==[True] and sha(c)==before and vars(c)['_language_token_distribution'] is altered
    assert 'present' not in vars(c.life)


def test_recovery_budget_admission_target_blindness_and_late_error(tiny,monkeypatch):
    c=owner(tiny,full=False,eventful=False);before=sha(c)
    for args in ({'mesh_recovery_extra_windows':True},{'mesh_recovery_extra_windows':17},{'release_adaptation':1}):
        with pytest.raises(ValueError):run_native_generation_probe(c,[CASE],**args)
        assert sha(c)==before
    r=run_native_generation_probe(c,[CASE],max_tokens=1,mesh_recovery_extra_windows=1)['rows'][0]
    different=GenerationCase(CASE.case_id,CASE.family_id,CASE.prompt,('unrelated target',))
    assert r==run_native_generation_probe(c,[different],max_tokens=1,mesh_recovery_extra_windows=1)['rows'][0]
    with pytest.raises(TimeoutError):run_native_generation_probe(c,[CASE],max_tokens=1,mesh_recovery_extra_windows=1,max_physical_ticks=1)
    assert sha(c)==before
    original=c.life.present
    def fail(*a,**kw):
        original(*a,**kw);raise RuntimeError('late window error')
    monkeypatch.setattr(c.life,'present',fail);before=sha(c)
    with pytest.raises(RuntimeError,match='late window error'):
        run_native_generation_probe(c,[CASE],max_tokens=1,mesh_recovery_extra_windows=1)
    assert sha(c)==before and vars(c.life)['present'] is fail and '_language_token_distribution' not in vars(c)
