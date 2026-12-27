"""Native Phase III contracts; synthetic CPU only."""
import copy
from types import SimpleNamespace

import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure, CASE, sha
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.research.cam_delivery import capture_distribution_delivery,_window_counts,score_reference_on_free_prefix


def test_source_receipt_distinguishes_silence_recurrence_raw_and_fresh():
    core=SimpleNamespace(moe_cortex=SimpleNamespace(columns=[0]),spiking_language_loop=SimpleNamespace(
        last_mesh_winner_count=1,last_zonal_spike_count=1))
    frame=SimpleNamespace(tick_id=12,active_zone_ids=(0,),spikes_by_zone=torch.tensor([[[1.,0.,0.,0.]]]),
         mesh_winner_zones=torch.tensor([[0,0,-1,-1]]),mesh_final_source=torch.tensor([[0,-2,-2,-1]]),
         mesh_activity=torch.tensor([[.4,.7,.1,0.]]))
    r=capture_distribution_delivery(core,[frame],SimpleNamespace(),True)
    assert r['totals']==dict(source_spikes=1,raw_proposals=2,final_fresh=1,final_recurrent=2,recurrent_over_raw=1,final_silent=1,destination_cells=4)
    assert r['stage']=='fresh_delivery' and r['first_fresh_tick']==12
    frame.mesh_final_source=torch.tensor([[-2,-2,-2,-1]])
    core.spiking_language_loop.last_mesh_winner_count=0
    r=capture_distribution_delivery(core,[frame],SimpleNamespace(),False)
    assert r['stage']=='recurrent_competition_without_fresh_winner' and r['first_fresh_tick'] is None
    frame.mesh_final_source=torch.tensor([[-1,-2,-2,-1]])
    with pytest.raises(ValueError,match='conservation'):capture_distribution_delivery(core,[frame],SimpleNamespace(),False)


@pytest.mark.parametrize('bad',['after_event','false_event','clock','budget','total'])
def test_recovery_receipt_rejects_forged_accounting(bad):
    r={'frames':[{'final_fresh':0},{'final_fresh':1}],
       'dwell':{'recovery_windows':[dict(window=0,actual_ticks=1,final_zonal_event=False),dict(window=1,actual_ticks=1,final_zonal_event=True)],
                'recovery_extra_windows_used':1,'recovery_total_ticks':2}}
    assert _window_counts(r,1)==(1,1)
    if bad=='after_event':r['frames'][0]['final_fresh']=1;r['dwell']['recovery_windows'][0]['final_zonal_event']=True
    if bad=='false_event':r['dwell']['recovery_windows'][1]['final_zonal_event']=False
    if bad=='clock':r['dwell']['recovery_windows'][0]['actual_ticks']=True
    if bad=='budget':r['dwell']['recovery_windows'].append(dict(window=2,actual_ticks=1,final_zonal_event=False))
    if bad=='total':r['dwell']['recovery_total_ticks']=3
    with pytest.raises(ValueError):_window_counts(r,1)


def test_reference_score_uses_only_actual_matching_prefix():
    core=SimpleNamespace(encode_text=lambda s:[1,2],eos_token_id=3,dendritic_plateau_readout=SimpleNamespace(max_pos=4))
    records=[dict(position=0,prefix=[],eventful=True,decoder_tokens=[1,2,3],raw_logits=torch.tensor([0.,1.,-1.])),
             dict(position=1,prefix=[2],eventful=True,decoder_tokens=[1,2,3],raw_logits=torch.tensor([0.,1.,-1.]))]
    result=score_reference_on_free_prefix(core,'test',records)
    assert [r['status'] for r in result['positions']]==['scored','prefix_diverged','not_reached']
    assert result['positions'][0]['rank']==2 and result['scored_positions']==1
    records[0]['eventful']=False
    r=score_reference_on_free_prefix(core,'test',records[:1]);assert r['positions'][0]['status']=='eventless' and r['mean_nll_scored_only'] is None


@pytest.mark.parametrize('release,cap',[(False,0),(False,1),(True,0),(True,1)])
def test_real_full_window_event_receipt_rolls_back(tiny,release,cap):
    c=configure(tiny,True);before=sha(c)
    result=run_native_generation_probe(c,[CASE],max_tokens=2,release_adaptation=release,recovery_windows=cap,detailed_delivery=True)
    row=result['rows'][0]
    assert row['native_surface_verified'] and len(row['observed_fast_release'])==int(release)
    assert row['adaptation_release']['applied'] is release
    for record in row['raw_decisions']:
        f=record['delivery'];assert f['eventful'] is record['eventful']
        assert [x['tick_id'] for x in f['frames']]==record['physical_observation']['frame_ticks']
        assert f['totals']['final_fresh']>0
    assert row['recovery']['extra_windows_used']==0
    assert sha(c)==before and '_language_token_distribution' not in vars(c) and 'release_fast_spike_adaptation' not in vars(c.moe_cortex)


def test_real_silent_recovery_bounded_and_no_fake_token(tiny):
    c=configure(tiny,False);before=sha(c)
    r=run_native_generation_probe(c,[CASE],max_tokens=2,recovery_windows=2,detailed_delivery=True)['rows'][0]
    assert not r['decision_ids'] and r['finish_reason']=='no_mesh_event'
    assert r['recovery']['extra_windows_used']==2 and r['recovery']['extra_ticks_used']==4
    assert r['raw_decisions'][0]['delivery']['first_fresh_tick'] is None
    assert sha(c)==before


def test_real_target_blind_detailed_native_receipts(tiny):
    c=configure(tiny,True);before=sha(c)
    def run(ref):return run_native_generation_probe(c,[GenerationCase('c','family',CASE.prompt,(ref,))],max_tokens=2,
                 release_adaptation=True,detailed_delivery=True)['rows'][0]
    a,b=run('Answer'),run('sensory')
    omit={'canonical_reference','eos_opportunities','content_exact','completed_correct'}
    assert {k:v for k,v in a.items() if k not in omit}=={k:v for k,v in b.items() if k not in omit}
    assert sha(c)==before


@pytest.mark.parametrize('field',['dwell','totals','release'])
def test_real_tampered_policy_result_rejected_and_anchor_restored(tiny,monkeypatch,field):
    c=configure(tiny,False);original=c.pure_neural_generate_response
    def altered(*a,**kw):
        r=original(*a,**kw)
        if field=='dwell':r['token_evidence_trace'][0]['adaptive_dwell']['recovery_total_ticks']+=1
        elif field=='totals':r['mesh_recovery']['extra_ticks_used']+=1
        else:r['cortical_fast_adaptation_release']['neurons_with_fast_offset']+=1
        return r
    monkeypatch.setattr(c,'pure_neural_generate_response',altered);before=sha(c)
    with pytest.raises(ValueError):run_native_generation_probe(c,[CASE],max_tokens=2,release_adaptation=True,recovery_windows=1,detailed_delivery=True)
    assert sha(c)==before and '_language_token_distribution' not in vars(c) and 'release_fast_spike_adaptation' not in vars(c.moe_cortex)


@pytest.mark.parametrize('kwargs',[{'recovery_windows':1},{'recovery_windows':True},{'release_adaptation':1},{'detailed_delivery':1}])
def test_invalid_policy_rejected_prior_to_ticks(tiny,kwargs):
    before=sha(tiny)
    with pytest.raises(ValueError):run_native_generation_probe(tiny,[CASE],**kwargs)
    assert sha(tiny)==before


def test_anchored_frontier_rejects_bad_budget_before_native_trace(tiny,tmp_path):
    from ziwago.research.cam_delivery_frontier import run_delivery_frontier
    from ziwago.organism.trace_anchor import save_trace_anchor
    c=configure(tiny,True); anchor_path=tmp_path/'anchor.pt';anchor=save_trace_anchor(c,anchor_path);before=sha(c)
    with pytest.raises(ValueError,match='dwell caps'):
        run_delivery_frontier(c,[CASE],anchor_path=anchor_path,anchor_receipt=anchor,disposable=True,dwell_caps=(1,))
    # Neither a partial report nor a leaked state is permitted on a physical budget failure.
    ref=GenerationCase('c','family','What neurons',('neurons',))
    with pytest.raises(TimeoutError):
        run_delivery_frontier(c,[ref],anchor_path=anchor_path,anchor_receipt=anchor,disposable=True,dwell_caps=(0,),max_tokens=4,max_physical_ticks=1)
    assert sha(c)==before
