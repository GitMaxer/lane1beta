from dataclasses import replace
from types import SimpleNamespace
import hashlib

import pytest
import torch

from tools.probes.deep_research.context_inventory import panel,matched,compare_wrappers
from tools.probes.deep_research.wrapper_consistency import propose_context_ridge
from tools.probes.deep_research.native_continual import TrainingCapture,feature_coordinates
from tools.probes.deep_research.compact_projector import advance_compact_projector
from ziwago.organism.trainer_handoff import data_sha256


def test_fresh_panel_balanced_factorial_and_pair_keys():
    ids,offsets,groups=panel(57)
    assert sorted(ids.values())==list(range(32)) and ids['<|endoftext|>']==31
    assert ids!=panel(58)[0] and sorted(offsets)==list(range(1,6))
    sets=[{c.pair for c in groups[g,0]} for g in ('train1','train2','train3','development','reserve')]
    assert sum(map(len,sets))==len(set.union(*sets))==55
    assert all(len(g)==44 for g in groups.values())
    for i in range(1,4):
        assert len(list(matched(groups[f'train{i}',0],groups[f'train{i}',1])))==44
        assert {c.sequence.prompt for c in groups[f'train{i}',0]}=={c.sequence.prompt for c in groups[f'seen{i}',0]}
        assert all(c.wrapper==2 for c in groups[f'seen{i}',2])
    with pytest.raises(ValueError):list(matched(groups['train1',0],groups['reserve',2]))


def fake_capture(loop,c,features,eventless=0):
    return TrainingCapture(c.sequence.case_id,c.sequence.family_id,c.sequence.split,
         hashlib.sha256(c.sequence.case_id.encode()).hexdigest(),tuple(loop.token_ids),
         feature_coordinates(loop),torch.tensor(features,dtype=torch.float32),
         torch.tensor(c.sequence.target_ids[:len(features)],dtype=torch.long),3,9,eventless)


def fixture():
    loop=SimpleNamespace(architecture_id='toy-contrast',d_features=3,token_ids=list(range(32)),
                         w_projector=torch.zeros(3,32))
    _,_,groups=panel(57)
    a,b=list(matched(groups['train1',0],groups['train1',1]))[0]
    ca=fake_capture(loop,a,[[1.,1.,0.],[0.,1.,1.],[1.,0.,1.]])
    cb=fake_capture(loop,b,[[1.,-1.,0.],[0.,-1.,1.],[1.,-1.,1.]])
    ledger=advance_compact_projector(loop,[ca,cb])
    return loop,a,ca,b,cb,ledger


def test_consistency_matches_explicit_normal_equation_and_rollback():
    loop,a,ca,b,cb,ledger=fixture();state=ledger['state'];sha=ledger['state_sha256']
    before=loop.w_projector.clone()
    out=propose_context_ridge(loop,state,expected_sha256=sha,pairs=[(a,ca,b,cb)],strength=1.)
    z=propose_context_ridge(loop,state,expected_sha256=sha,pairs=[(a,ca,b,cb)],strength=0.)
    assert torch.allclose(z['candidate'],ledger['candidate'],atol=1e-7,rtol=1e-6)
    d=ca.features.double()-cb.features.double()
    x=torch.cat([ca.features,cb.features]).double()
    y=torch.nn.functional.one_hot(torch.cat([ca.targets,cb.targets]),32).double()
    direct=torch.linalg.solve(x.T@x+d.T@d+.001*torch.eye(3,dtype=torch.float64),x.T@(y-1/32))
    assert torch.allclose(out['candidate'],direct.float(),atol=1e-6,rtol=1e-6)
    assert out['candidate_mean_logit_gap_sq']<=out['ordinary_mean_logit_gap_sq']+1e-12
    assert out['contrast_rows']==3 and not out['full_rhs_allocated']
    assert data_sha256(state)==sha and torch.equal(loop.w_projector,before)


def test_pair_provenance_no_reuse_holdout_or_misalignment():
    loop,a,ca,b,cb,ledger=fixture();state=ledger['state'];sha=ledger['state_sha256']
    def solve(pairs,**kwargs):return propose_context_ridge(loop,state,expected_sha256=sha,pairs=pairs,**kwargs)
    with pytest.raises(ValueError):solve([(a,ca,b,cb),(a,ca,b,cb)])
    with pytest.raises(ValueError):solve([(a,ca,b,replace(cb,features=cb.features*2))])
    with pytest.raises(ValueError):solve([(a,ca,replace(b,operation='swap'),cb)])
    with pytest.raises(ValueError):solve([(replace(a,sequence=replace(a.sequence,split='old_holdout')),ca,b,cb)])
    with pytest.raises(ValueError,match='budget'):solve([(a,ca,b,cb)],max_contrast_rows=2)
    with pytest.raises(ValueError):solve([(a,ca,b,cb)],strength=-1)
    eventless=fake_capture(loop,b,[[1.,-1.,0.],[0.,-1.,1.]],eventless=1)
    incomplete=advance_compact_projector(loop,[ca,eventless])
    with pytest.raises(ValueError,match='no fully aligned'):
        propose_context_ridge(loop,incomplete['state'],expected_sha256=incomplete['state_sha256'],pairs=[(a,ca,b,eventless)])




def test_component_gate_does_not_trade_role_accuracy_for_invariance():
    from copy import deepcopy
    from tools.probes.deep_research.context_inventory import context_component_gate
    def variant(correct):
        return dict(rows=[dict(case_id='x',expected_ids=(1,2,31),completed_exact=correct)],
                    exact=int(correct),learned_eos=1,eventless=0,
                    contrasts=dict(order_pair_exact=int(correct),operation_pair_exact=int(correct),quadruple_exact=int(correct)))
    good_retention=dict(baseline_correct=1,lost_correct=0,eventless_delta=0,eos_delta=0)
    def report(shifted):
        seen=lambda:{'variants':{'0':variant(True),'2':variant(True)}}
        return {'stage1':{'groups':{'seen1':seen()}},'stage2':{'groups':{'seen2':seen()}},
                'stage3':{'groups':{'reserve':{'variants':{'0':variant(True),'2':variant(shifted)},
               'paired':{'both_exact':int(shifted)}},**{g:seen() for g in ('seen1','seen2','seen3')}},
               'retention':{g:{w:dict(good_retention) for w in ('0','2')} for g in ('seen1','seen2')}}}
    multi,ridge=report(False),report(True)
    assert context_component_gate(multi,ridge)['component_candidate_pass']
    bad=deepcopy(ridge);bad['stage3']['groups']['reserve']['variants']['0']=variant(False)
    assert not context_component_gate(multi,bad)['component_candidate_pass']
    bad=deepcopy(ridge);bad['stage3']['retention']['seen1']['0']['lost_correct']=1
    assert not context_component_gate(multi,bad)['component_candidate_pass']
    assert not context_component_gate(multi,multi)['component_candidate_pass']
