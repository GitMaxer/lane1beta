import copy
import pytest
import torch

from ziwago.core.multirate import MinicolumnStateHierarchy
from ziwago.organism.trainer_handoff import HandoffError
from test_trace_acceptance import plan, report, judge
from test_v19_apical_feedback import readout_with_episode


def _equal(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: _equal(a[k],b[k])
    else:
        assert a==b


@pytest.mark.parametrize('n,batch',[(35,1),(1024,3)])
def test_batched_tile_decisions_exact_128_ticks(n,batch):
    g=torch.Generator().manual_seed(74)
    h=MinicolumnStateHierarchy(n,causal_check_interval=16)
    ref=copy.deepcopy(h)
    ref._tier_host_values=lambda x,y: None
    for tick in range(128):
        aff=torch.randn(batch,n,generator=g)*.01
        spk=torch.zeros_like(aff)
        if tick%32>=23:
            aff[:,::17]=.2; spk[:,::19]=1
        if tick%31==28: aff[0,-1]=float('nan')
        v=torch.randn(batch,n,generator=g)-70
        ad=torch.rand(batch,n,generator=g)
        conductances={} if tick<32 else {k:torch.rand(batch,n,generator=g) for k in ('g_ampa','g_nmda','g_gaba')}
        args=(tick,aff,spk,v,ad)
        x=h.update_tiers(*args,**conductances)
        y=ref.update_tiers(*args,**conductances)
        _equal(x,y)
        for k,val in vars(h).items():_equal(val,vars(ref)[k])
    assert h.total_exact_wakeups>0


def test_apical_new_matrix_same_cue_logit_step_bound():
    ro=readout_with_episode()
    cue=torch.nn.functional.normalize(torch.randn(64,generator=torch.Generator().manual_seed(7)),dim=0)
    d=ro.apical_episode_code(cue)
    basal,core=ro.w_dend_out.clone(),ro.w_core_dend_out.clone()
    def logits():
        return ro._sparse_logits(d,ro.w_swr_dend_out,4)*ro.apical_replay_gain
    for i in range(16):
        before=logits()
        r=ro.imprint_apical_replay([cue],[10+i%4],f_mod=1.5)
        step=(logits()-before).abs().max().item()
        assert 0<step<=.50001
        assert r['apical_replay_step_limited']==1
    assert torch.equal(basal,ro.w_dend_out) and torch.equal(core,ro.w_core_dend_out)


def test_common_mode_forgetting_is_not_retention():
    p=plan(); r=report(p)
    for arm in r['arms'].values(): arm['probe']['endpoints']['4']['old']['score']=.1
    out=judge(p,r)
    gate=out['arms']['full']['endpoint_gates'][4]
    assert out['x_ticks'] is None and not gate['pass']
    assert gate['retention_failures']==[]
    assert gate['initial_retention_failures']==gate['baseline_drift_failures']==['old']


def test_different_warmup_stimulus_order_rejected():
    p=plan();p['fit_case_ids'].append('fitB');p['warmup_case_ids'].append('fitB')
    r=report(p);r['arms']['full']['probe']['warmup_trace'][1]['case_id']='fitB'
    with pytest.raises(HandoffError,match='matched warmup schedule'):judge(p,r)


def test_rolling_exposure_not_a_single_lucky_observation():
    p=plan();p['rolling_exposure']={'window_ticks':2,'min_active_per_zone':1}
    r=report(p);assert judge(p,r)['x_ticks']==0
    # both zones seen over all four ticks, but last two never excite zone 1.
    for row in r['arms']['full']['probe']['warmup_trace'][2:]:
        row['zones']=[{'zone':0,'active':True,'rate':.05},{'zone':1,'active':False,'rate':0.}]
    out=judge(p,r);assert out['x_ticks'] is None
    assert out['arms']['full']['settling']['corridor']['rolling_exposure_failures']==[1]


def test_sws_salience_sort_preserves_episode_identity():
    from types import SimpleNamespace
    from ziwago.organism.sleep import execute_sws_synaptic_homeostasis_and_pruning
    ro=readout_with_episode()
    ro.w_ca3_attractors=torch.eye(64)[:4].clone()
    ro.w_ca3_sdr=torch.zeros((4,2048));ro.w_ca3_sdr[:,0]=torch.arange(4)
    ro.w_ca3_salience=torch.tensor([.1,.4,.3,.2])
    for i in range(4):ro.upsert_episode_trace(i,[10+i,10])
    ro.register_episode_trace(2,[11,12])
    assert ro.episode_trace_status(2)=='ambiguous'
    ro.w_ca3_episode_links={0:1,1:2,2:3}
    org=SimpleNamespace(dendritic_plateau_readout=ro,_apical_episode_cache={'stale':0})
    execute_sws_synaptic_homeostasis_and_pruning(org)
    assert ro.w_ca3_sdr[:,0].tolist()==[1,2,3,0]
    assert [ro.episode_trace(i) for i in range(4)]==[[11,10],[],[13,10],[10,10]]
    assert ro.episode_trace_status(1)=='ambiguous'
    assert ro.w_ca3_episode_links=={3:0,0:1,1:2}
    assert org._apical_episode_cache is None


def test_ca3_compaction_preserves_optional_contrast_address():
    from types import SimpleNamespace
    from ziwago.organism.sleep import retain_ca3_pole_identity
    from ziwago.cognition.language.contrast_memory import ContrastMemory
    ro=readout_with_episode()
    ro.w_ca3_attractors=torch.eye(64)[:3].clone()
    ro.w_ca3_sdr=torch.zeros((3,2048));ro.w_ca3_salience=torch.ones(3)
    ro.last_top_pole_idx=1
    contrast=ContrastMemory.fit(ro.w_ca3_attractors,[(1,'blue circle','red circle',torch.eye(64)[2])])
    org=SimpleNamespace(dendritic_plateau_readout=ro,ca3_contrast_memory=contrast,_apical_episode_cache={'old':1})
    remap=retain_ca3_pole_identity(org,[1,0])
    assert remap=={1:0,0:1} and ro.last_top_pole_idx==0 and org._apical_episode_cache is None
    stored=org.ca3_contrast_memory.state_dict()['rows']
    assert list(stored)==[0] and torch.equal(stored[0]['pole'],ro.w_ca3_attractors[0])
    cue,meta=org.ca3_contrast_memory.transmit(0,'blue circle',ro.w_ca3_attractors[0])
    assert meta['calibrated'] and torch.equal(cue,ro.w_ca3_attractors[0])


def test_pinned_schedule_and_additional_endpoints():
    p=plan();p['fit_case_ids'].append('fitB');p['warmup_case_ids'].append('fitB')
    p['warmup_case_schedule']=['fit','fitB','fit','fit'];r=report(p)
    with pytest.raises(HandoffError,match='pinned case schedule'):judge(p,r)
    p=plan();p['checkpoint_offsets']=[1,3];p['rolling_exposure']={'window_ticks':2,'min_active_per_zone':[1,1]}
    r=report(p)
    for arm in r['arms'].values():
        arm['probe']['endpoints']['1']=copy.deepcopy(arm['probe']['endpoints']['0'])
        arm['probe']['endpoints']['3']=copy.deepcopy(arm['probe']['endpoints']['2'])
        arm['probe']['warmup_wall_seconds_by_offset'].update({'1':.1,'3':.3})
    assert judge(p,r)['x_ticks']==0
    r['arms']['full']['probe']['endpoints']['3']['old']['score']=.1
    assert judge(p,r)['x_upper_bound_ticks'] is None
