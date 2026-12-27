"""Research references and native shadow contracts; no full-organism claims."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from ziwago.research.memory import (
    provenance_fusion, constrained_ca3_delta, bounded_ca3_delta, EpisodeVersion,
    VersionLedger, dual_address_scores, RetractableRidge,
)
from ziwago.research.dynamics import (
    ordered_trace_step, ReplayItem, replay_plan, diffusive_credit_step,
    verification_plan, successor_step,
)
from ziwago.research.frontier import candidate_frontier


def test_correlated_duplicate_is_not_independent():
    for count in (1,2,4,8):
        cov=np.eye(count+1)
        cov[:count,:count]=1; cov[-1,-1]=.64
        cues=np.array([[1.]]*count+[[-1.]])
        result=provenance_fusion(cues,cov,[('root',)]*count+[('other',)],shrinkage=0)
        assert result['converged'] and not result['execution_permitted']
        assert np.isclose(result['weights'][:count].sum(),.64/1.64)
        assert np.isclose(result['weights'].sum(),1)
        assert np.isclose(result['cue'][0],(.64-1)/1.64)


def test_transitive_ancestry_missing_and_invalid_covariance():
    x=np.arange(4.)[:,None]; cov=np.eye(4)
    result=provenance_fusion(x,cov,[['a'],['b'],['b','c'],['a','c']])
    assert result['groups']==[[0,1,2,3]]
    assert provenance_fusion(x,cov,[['a'],[],['b'],['c']])['status']=='unverified_ancestry'
    cov[0,0]=-1
    with pytest.raises(ValueError): provenance_fusion(x,cov,[['a']]*4)


@pytest.mark.parametrize('seed',range(5))
def test_projection_preserves_anchors_and_input(seed):
    rng=np.random.default_rng(seed); n=32
    W=np.zeros((n,n)); k=rng.choice([-1.,1.],n)
    a=rng.choice([-1.,1.],(8,n)); v=rng.choice([-1.,1.],n)
    report=constrained_ca3_delta(W,k,v,a)
    assert report['admitted_in_reference'] and not report['execution_permitted']
    assert np.array_equal(W,np.zeros_like(W))
    c=report['candidate']
    np.testing.assert_allclose(c@k,v,atol=1e-8)
    np.testing.assert_allclose(c@a.T,0,atol=1e-8)
    assert not np.any(np.diag(c))


def test_nonresolvable_box_and_budget_rejected():
    w=np.zeros((4,4)); k=np.ones(4); v=np.ones(4)
    collision=constrained_ca3_delta(w,k,v,k[None])
    assert not collision['admitted_in_reference'] and len(collision['blocked_rows'])==4
    box=constrained_ca3_delta(w,k,v*100,np.empty((0,4)))
    assert 'box_violation' in box['reasons']
    budget=constrained_ca3_delta(w,k,v,np.empty((0,4)),max_delta_norm=.01)
    assert 'delta_budget' in budget['reasons']
    bounded=bounded_ca3_delta(w,k,v*100,k[None])
    assert np.max(np.abs(bounded['candidate']))<=1
    assert np.all(np.diag(bounded['candidate'])==0)
    assert not bounded['execution_permitted']


def test_version_clock_and_conflicting_siblings():
    k=('a','directed_relation','scope'); r=EpisodeVersion(k,'v1','ep1','src1',0,None,1)
    l=VersionLedger(); l.append(r)
    l.append(EpisodeVersion(k,'v2','ep2','src2',10,None,20,'v1'))
    assert l.lookup(k,valid_at=12,known_at=19)['version_ids']==('v1',)
    assert l.lookup(k,valid_at=5,known_at=30)['version_ids']==('v1',)
    assert l.lookup(k,valid_at=15,known_at=30)['version_ids']==('v2',)
    assert l.lookup(k,valid_at=12,known_at=0)['status']=='unknown'
    l.append(EpisodeVersion(k,'v3','ep3','src3',10,None,21,'v1'))
    assert l.lookup(k,valid_at=12,known_at=30)['status']=='contested'
    with pytest.raises(ValueError): l.append(r)
    with pytest.raises(ValueError): l.append(replace(r,version_id='v4',semantic_key=('b','r','s'),supersedes='v1',recorded_at=30))


def test_two_addresses_different_roles():
    r=dual_address_scores([[1,0],[1,0]],[[1,0],[-1,0]],[1,0],[1,0])
    assert r['semantic'][0]==r['semantic'][1]
    assert r['identity'][0]>r['identity'][1]
    assert np.argmax(r['combined'])==0


def test_transaction_revision_rebuild_and_reject_repeat():
    x=np.array([1.,-1.,1.,-1.]); y=x[::-1].copy(); a=RetractableRidge(4)
    a.transact('a',key=x,value=y); original=a.snapshot_digest()
    a.transact('b',remove='a',key=x,value=-y)
    b=RetractableRidge(4); b.transact('b',key=x,value=-y)
    assert a.snapshot_digest()==b.snapshot_digest()
    a.transact('c',remove='b',key=x,value=y)
    assert a.snapshot_digest()==original
    before=a.snapshot_digest()
    with pytest.raises(ValueError): a.transact('b',remove='c')
    with pytest.raises(ValueError): a.transact('d',remove='a')
    assert a.snapshot_digest()==before
    solved=a.solve()
    assert np.all(np.diag(solved)==0)
    c,m=a.statistics()
    for i in range(4):
        other=np.arange(4)!=i
        np.testing.assert_allclose(solved[i,other]@c[np.ix_(other,other)],m[i,other])


def test_order_signature_reverses_prior_state():
    p=np.array([[1.,0.]]); q=np.array([[0.,1.]])
    z=np.zeros(1); s=np.zeros(2); a=np.array([1.,0.]); b=a[::-1]
    sa,za=ordered_trace_step(s,z,a,p,q,alpha=.9,beta=.9)
    sb,zb=ordered_trace_step(s,z,b,p,q,alpha=.9,beta=.9)
    _,ab=ordered_trace_step(sa,za,b,p,q,alpha=.9,beta=.9)
    _,ba=ordered_trace_step(sb,zb,a,p,q,alpha=.9,beta=.9)
    assert ab[0]==-ba[0]==1.


def test_replay_budget_scope_and_coverage():
    items=[ReplayItem('a','1',4,1,2),ReplayItem('b','1',3,1,2),
           ReplayItem('c','2',1,1,2),ReplayItem('old','3',100,1,1,valid_for_scope=False)]
    r=replay_plan(items,4,family_floor=True)
    assert r['episode_ids']==('a','c') and r['planned_ticks']==4
    assert r['scope_rejected']==('old',) and not r['execution_permitted']
    with pytest.raises(ValueError): replay_plan(items+[items[0]],4)


def test_late_signed_credit_and_shuffled_topology():
    p=np.array([[0.,1.],[1.,0.]])
    e=np.array([[1.,0.],[0.,1.]])
    first=diffusive_credit_step([0,0],p,[1,0],e,alpha=.5,eta=.2)
    second=diffusive_credit_step(first['modulation'],p,[0,0],e,alpha=.5,eta=.2)
    assert second['delta'][1,1]>0 and second['delta'][0,1]==0
    opposite=diffusive_credit_step([0,0],p,[-1,0],e,alpha=.5,eta=.2)
    np.testing.assert_array_equal(opposite['delta'],-first['delta'])
    shuffled=diffusive_credit_step(first['modulation'],np.eye(2),[0,0],e,alpha=.5,eta=.2)
    assert shuffled['delta'][1,1]==0
    with pytest.raises(ValueError): diffusive_credit_step([0,0],p*2,[0,0],e,alpha=.5,eta=.2)


def test_verification_and_successor_fail_closed():
    kwargs=dict(cost_weight=.1,max_ticks=4,remaining_ticks=3,observed=True,conflict=True)
    assert verification_plan(1,2,**kwargs)['requested_ticks']==2
    assert verification_plan(1,4,**kwargs)['requested_ticks']==0
    assert verification_plan(1,2,**{**kwargs,'observed':False})['requested_ticks']==0
    args=([0,0],[1,0],[0,2])
    r=successor_step(*args,alpha=.5,gamma=.9,contiguous=True,same_scope=True)
    np.testing.assert_allclose(r['state'],[.5,.9])
    r=successor_step(*args,alpha=.5,gamma=.9,contiguous=True,same_scope=False)
    np.testing.assert_allclose(r['state'],[0,0])


@pytest.mark.parametrize('bits',[4,6,8])
def test_frontier_exact_on_random_and_ties(bits):
    rng=np.random.default_rng(42); w=rng.normal(size=(256,32)); w[1]=w[0]
    for _ in range(8):
        h=rng.normal(size=32)
        r=candidate_frontier(w,h,bits=bits)
        assert r['oracle_match'] and not r['execution_permitted']
        assert r['winner_index'] in r['candidates']
    r=candidate_frontier(w,np.zeros(32),bits=bits)
    assert r['winner_index']==0 and r['candidate_count']==len(w)


def test_native_ancestry_abstains_instead_of_inventing():
    from ziwago.research.native import observed_ancestry
    r=observed_ancestry({'episodic_mesh_provenance':{'mesh_source_episode_ids':[1,1,'2']},'ca3_pole_idx':1})
    assert r['sources']['episodic']['episode_ids']==(1,'2')
    assert r['sources']['ca3']['status']=='unobserved'
    assert not r['complete'] and not r['gate_applied']


def test_native_ca3_preview_preserves_actual_owner():
    import torch
    from ziwago.config import HippocampusCfg
    from ziwago.memory.hippocampus import Hippocampus
    from ziwago.research.native import preview_ca3_native
    hip=Hippocampus(HippocampusCfg(n_ec=8,n_dg=16,n_ca3=16),seed=42)
    cue=torch.tensor([1.,-1.]*8); v=torch.tensor([1.,1.,-1.,-1.]*4)
    prior=torch.tensor([1.,1.,1.,-1.]*4)
    hip.ca3_store_pair(cue,v)
    before=hip.w_ca3_assoc.clone(); rng=torch.get_rng_state().clone()
    r=preview_ca3_native(hip,cue,-v,[prior],snapshot_id='fixture')
    assert r['owner']=='Hippocampus.w_ca3_assoc'
    assert not r['native_write_performed'] and not r['release_permitted']
    assert torch.equal(before,hip.w_ca3_assoc) and torch.equal(rng,torch.get_rng_state())
    with pytest.raises(ValueError): preview_ca3_native(hip,torch.zeros(16),v,[],snapshot_id='fixture')


def test_native_sll_shadow_preserves_genuine_fixture_scores():
    import torch
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    from ziwago.research.native import shadow_sll_frontier
    # Same event fixture as existing tests; native feature map, not full G3.
    from test_coincidence_sll import _out
    loop=CoincidenceLanguageLoop(SimpleNamespace(n_columns=2,neurons_per_column=128,n_in=64))
    ids=list(range(32)); loop.ensure_tokens(ids)
    with torch.no_grad(): logits=loop.predict(_out(),ids)
    before=loop.w_projector.clone(); feature=loop.last_features.clone(); rng=torch.get_rng_state().clone()
    r=shadow_sll_frontier(loop,ids,logits,snapshot_id='fixture')
    assert r['status']=='shadow_measured' and r['native_winner_inside_frontier']
    assert r['reference_winner_matches_native'] and not r['execution_permitted']
    assert torch.equal(before,loop.w_projector) and torch.equal(feature,loop.last_features) and torch.equal(rng,torch.get_rng_state())
    assert shadow_sll_frontier(loop,ids,logits+1,snapshot_id='fixture')['status']=='native_score_contract_mismatch'
    loop.last_spike_nonzero=False
    assert shadow_sll_frontier(loop,ids,logits,snapshot_id='fixture')['status']=='no_mesh_event'


def test_fixed_cue_controls_have_no_answer_path():
    import torch
    from ziwago.research.native import controlled_cue,validate_cue_control
    cue=torch.tensor([1.,2.,3.,4.]); original=cue.clone()
    sham,report=controlled_cue(cue,'sham')
    assert sham[0] is cue and report['duplicate_count']==1
    dupe,report=controlled_cue(cue,'duplicate')
    assert len(dupe)==2 and dupe[0] is dupe[1] and report['duplicate_count']==2
    rot,report=controlled_cue(cue,'rotate')
    assert torch.equal(rot[0],torch.roll(cue,1))
    assert np.isclose(report['original_norm'],report['controlled_norm'])
    assert torch.equal(cue,original)
    assert controlled_cue(torch.zeros(4),'duplicate')[1]['status']=='source_unavailable'
    assert controlled_cue(torch.ones(4),'rotate')[1]['status']=='rotation_invariant'
    with pytest.raises(ValueError): validate_cue_control(('readout',cue))
    with pytest.raises(ValueError): validate_cue_control(('readout','answer'))


def test_native_cue_control_sham_parity_and_evaluation_only():
    import torch
    from test_v19_spiking_language import tiny_core
    c=tiny_core()
    c.dendritic_plateau_readout._ensure_token_col(1)
    c.spiking_language_loop.ensure_tokens([1])
    q=torch.ones(64)/8
    before=c.spiking_language_loop.w_projector.clone()
    rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError,match='read-only'):
        c._language_token_distribution(q,[],0,use_tdr=False,research_cue_control=('readout','duplicate'))
    assert torch.equal(rng,torch.get_rng_state())
    with c.evaluation_context():
        snapshot=c.export_runtime_state(reuse_tensors=True)
        branches={}
        for arm in (None,'sham','duplicate','rotate'):
            c.load_runtime_state(snapshot,remove_missing_attributes=True)
            ids,scores,_,_=c._language_token_distribution(q,[],0,use_tdr=False,
                **({'research_cue_control':('readout',arm)} if arm else {}))
            branches[arm]=(ids,scores.clone(),dict(c._last_mesh_context))
        assert branches[None][0]==branches['sham'][0]==branches['duplicate'][0]==branches['rotate'][0]
        assert torch.equal(branches[None][1],branches['sham'][1])
        assert 'research_cue_control' not in branches[None][2]
        duplicated=branches['duplicate'][2]
        assert duplicated['research_cue_control']['status']=='controlled'
        assert duplicated['input_sources']==branches[None][2]['input_sources']+1
        rotated=branches['rotate'][2]['research_cue_control']
        assert np.isclose(rotated['original_norm'],rotated['controlled_norm'])
    assert torch.equal(before,c.spiking_language_loop.w_projector)
    assert torch.equal(rng,torch.get_rng_state())


def test_receipt_reload_bounds_and_tamper():
    import copy
    ridge=RetractableRidge(4,max_receipts=2,max_receipt_ids=3)
    k=[1.,-1.,1.,-1.]
    ridge.transact('a',key=k,value=k)
    ridge.transact('b',remove='a',key=k,value=[-x for x in k])
    restored=RetractableRidge.from_state_dict(ridge.state_dict())
    assert restored.snapshot_digest()==ridge.snapshot_digest()
    assert restored.state_dict()==ridge.state_dict()
    with pytest.raises(ValueError): restored.transact('a',remove='b')
    bad=copy.deepcopy(ridge.state_dict());bad['active'][0]['value'][0]+=1
    with pytest.raises(ValueError,match='digest'): RetractableRidge.from_state_dict(bad)
    restored.transact('c',remove='b')
    before=restored.state_dict()
    with pytest.raises(ValueError,match='history capacity'): restored.transact('d',key=k,value=k)
    assert restored.state_dict()==before


def test_bitemporal_late_correction_expiration_and_return_to_prior():
    k=('entity','directed_relation','scope'); l=VersionLedger()
    l.append(EpisodeVersion(k,'a','episode-a','source-a',0,None,1))
    # A historically bounded fact becomes known after the period ended.
    l.append(EpisodeVersion(k,'b','episode-b','source-b',10,20,30,'a'))
    assert l.lookup(k,valid_at=10,known_at=29)['version_ids']==('a',)
    assert l.lookup(k,valid_at=10,known_at=30)['version_ids']==('b',)
    assert l.lookup(k,valid_at=19,known_at=30)['version_ids']==('b',)
    assert l.lookup(k,valid_at=20,known_at=30)['version_ids']==('a',)
    l.append(EpisodeVersion(k,'c','episode-c','source-c',20,None,31,'b'))
    assert l.lookup(k,valid_at=21,known_at=30)['version_ids']==('a',)
    assert l.lookup(k,valid_at=21,known_at=31)['version_ids']==('c',)
    assert l.lookup(('entity','reversed_relation','scope'),valid_at=21,known_at=31)['status']=='unknown'


def test_native_ca3_component_probe_reports_negative_controls():
    from tools.probes.deep_research_v_ca3_native import run
    report=run(seeds=(42,),width=16,count=4)
    assert len(report['rows'])==3*6*2
    assert not report['release_permitted'] and not report['native_write_performed']
    assert {r['encoding'] for r in report['rows']}=={'binary','bipolar'}
    assert all(r['protected_total']==3 for r in report['rows'])
    for row in report['rows']:
        assert 0<=row['protected_correct']<=row['protected_total']
        if row['method']=='protected_or_abstain' and not row['projection_admitted']:
            baseline=next(r for r in report['rows'] if r['flip']==row['flip'] and r['encoding']==row['encoding'] and r['method']=='unchanged')
            assert row['association_sha256']==baseline['association_sha256']
            assert row['current_correct']==baseline['current_correct']


def test_native_dg_geometry_does_not_consume_usage_or_invent_distinct_address():
    import torch
    from ziwago.config import HippocampusCfg
    from ziwago.memory.hippocampus import Hippocampus
    from ziwago.research.native import preview_dg_geometry
    h=Hippocampus(HippocampusCfg(n_ec=8,n_dg=32,n_ca3=16),seed=42)
    q=torch.tensor([1.,-1.,1.,-1.,1.,-1.,1.,-1.])
    before=h.dg_usage.clone(); rng=torch.get_rng_state().clone()
    result=preview_dg_geometry(h,torch.stack([q,q,-q]),snapshot_id='fixture')
    assert result['dg_unique']<=2
    assert result['informative_ca3_unique']<=2
    assert np.isclose(result['dg_cosine'][0,1],1.)
    assert torch.equal(before,h.dg_usage) and torch.equal(rng,torch.get_rng_state())
    assert not result['release_permitted']
