from collections import Counter
import copy
import pytest
import torch

from ziwago.research.dual_role_inventory import panel,matched,dual_contrasts,paired_variants
from ziwago.research.role_boundary import boundary_view,validate_boundary,fit_boundary_scaffold
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop
from ziwago.organism.trainer_handoff import data_sha256


def test_same_bag_distinct_role_gold_and_no_operand_pair_leakage():
    ids,offsets,groups=panel(77)
    assert sorted(ids.values())==list(range(32))
    assert set(offsets)==set(range(1,6))
    sets=[{tuple(sorted(c.operands)) for c in groups[n,'suffix',0]} for n in ('train1','train2','train3','development','reserve')]
    assert sum(map(len,sets))==len(set.union(*sets))==55
    r=groups['reserve','suffix',0]
    for i in range(0,len(r),4):
        a,b,c,d=r[i:i+4]
        assert a.variant==0 and c.variant==1 and a.operation==c.operation=='copy'
        assert Counter(a.sequence.prompt.split())==Counter(c.sequence.prompt.split())
        assert a.sequence.target_ids!=c.sequence.target_ids
        assert a.operands[0]==c.nuisance and c.operands[0]==a.nuisance
        assert a.sequence.target_ids[:2]==b.sequence.target_ids[:2][::-1]
    assert len(list(matched(r,groups['reserve','before',1])))==44
    assert len({c.nuisance for c in groups['train1','suffix',0]})==11


def fixture(seed=77):
    from tools.probes.deep_research_v_dual_role import make_core,configure
    ids,_,groups=panel(seed);core=make_core(seed,ids);p,sha=configure(core,ids,groups)
    return core,groups,p,sha


def test_boundary_dynamic_selects_roles_not_global_token_id_and_unknown_fallback():
    core,g,p,sha=fixture()
    a,b=list(matched(g['reserve','suffix',0],g['reserve','before',1]))[0]
    swapped=g['reserve','before',1][2]
    with core.evaluation_context():
        _,x,_,_=boundary_view(core,a.sequence.prompt,'role_marker')
        _,y,_,r=boundary_view(core,b.sequence.prompt,'role_marker')
        _,z,_,_=boundary_view(core,swapped.sequence.prompt,'role_marker')
        assert x==y and x!=z and r['kept_positions']==[3,4,5]
        _,u,_,_=boundary_view(core,b.sequence.prompt,'role_blacklist')
        _,v,_,_=boundary_view(core,swapped.sequence.prompt,'role_blacklist')
        assert u==v and len(u)==1
        ids,selected,_,receipt=boundary_view(core,g['reserve','before',2][0].sequence.prompt,'role_marker')
        assert tuple(selected)==ids and receipt['fallback_reason']=='unsupported_or_ambiguous_marker'
        bad='[ cue0 } copy cue1 cue2'
        ids,selected,_,receipt=boundary_view(core,bad,'role_marker')
        assert tuple(selected)==ids and receipt['fallback_reason'] is not None
    tampered=copy.deepcopy(p);tampered['nuisance_ids']=(999,)
    with pytest.raises(ValueError):validate_boundary(tampered,sha)
    with pytest.raises(ValueError):validate_boundary(tampered,data_sha256(tampered))
    with pytest.raises(ValueError):fit_boundary_scaffold(core,['copy cue0 cue1 [ cue2 ]','{ cue2 } copy cue0 cue1'],p['marker_pairs'])


def test_native_same_intent_invariant_but_meaning_change_not_collapsed():
    core,g,_,_=fixture()
    a,b=list(matched(g['reserve','suffix',0],g['reserve','before',1]))[0]
    changed=g['reserve','before',1][2]
    before=data_sha256(core.export_runtime_state())
    r=score_closed_loop(core,[a.sequence,b.sequence,changed.sequence],query_preparation_mode='role_marker')
    rr=[row['research_role_boundary'] for row in r['rows']]
    assert rr[0]['chosen_pole_sha256']==rr[1]['chosen_pole_sha256']!=rr[2]['chosen_pole_sha256']
    assert all(x['decoder_logit_path'] is False for x in rr)
    assert data_sha256(core.export_runtime_state())==before
    p=score_closed_loop(core,[b.sequence,changed.sequence],query_preparation_mode='role_blacklist')
    assert p['rows'][0]['research_role_boundary']['chosen_pole_sha256']==p['rows'][1]['research_role_boundary']['chosen_pole_sha256']
    assert data_sha256(core.export_runtime_state())==before
    train=g['train1','suffix',0][0]
    c=capture_training_sequence(core,train.sequence,query_preparation_mode='role_marker')
    assert c.features.shape==(3,516) and c.eventless_positions==0
    assert data_sha256(core.export_runtime_state())==before
    with pytest.raises(ValueError,match='read-only'):
        core.pure_neural_generate_response(train.sequence.prompt,max_tokens=1,query_preparation_mode='role_marker',release_adaptation=False)
    assert data_sha256(core.export_runtime_state())==before
    with pytest.raises(ValueError,match='research-only'):
        core.train_wave_with_neuromodulator_reward([],query_preparation_mode='role_marker')


def test_dual_role_scoring_requires_correct_eos_and_same_bag_contrast():
    core,g,_,_=fixture();cases=g['reserve','before',1][:4]
    r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode='role_marker')
    metrics=dual_contrasts(cases,r)
    assert metrics['dual_role_pairs']==2 and metrics['operation_pairs']==2
    other=g['reserve','suffix',0][:4]
    rr=score_closed_loop(core,[c.sequence for c in other],query_preparation_mode='role_marker')
    compare=paired_variants(other,rr,cases,r)
    assert compare['same_chosen_pole']==4 and compare['equal_outputs']==4
    forged=copy.deepcopy(r);forged['rows'][0]['completed_exact']=not forged['rows'][0]['completed_exact']
    with pytest.raises(ValueError):dual_contrasts(cases,forged)
