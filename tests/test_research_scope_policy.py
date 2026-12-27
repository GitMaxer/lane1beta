import copy
import pytest
import torch

from ziwago.research.scope_inventory import panel,FAMILIAR,CROSSED,CELLS,calibration_judgments,plain,move,score_scope,audit_protected_content
from ziwago.research.scope_policy import fit_scope_policy,scope_view,validate_scope_policy
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop
from ziwago.organism.trainer_handoff import data_sha256


def fixture(seed=97):
    from tools.probes.deep_research_v_scope import make_core,configure
    ids,_,groups=panel(seed);core=make_core(seed,ids);p,sha,d,dsha,f,pol=configure(core,ids,groups,seed)
    return core,ids,groups,p,sha,pol


def test_scope_panel_has_disjoint_effective_pairs_and_equal_judgment_budget():
    ids,_,g=panel(97)
    assert sorted(ids.values())==list(range(32))
    sets=[]
    for name in ('train1','train2','train3','development','reserve'):
        cases=g[name,*FAMILIAR]
        sets.append({tuple(sorted(c.operands if c.mode=='note' else (c.operands[0],c.payload))) for c in cases})
    assert sum(map(len,sets))==len(set.union(*sets))==55
    f,pos,inf=calibration_judgments(97,g)
    assert len(set(f))==len(pos)==len(inf)==4 and all(j[2] for j in pos) and sum(j[2] for j in inf)==3
    for cell in CELLS:
        c=g['reserve',*cell]
        assert len(c)==44
        for i in range(0,44,4):
            assert c[i].mode=='note' and c[i+2].mode=='scope'
            assert c[i].operands==c[i+2].operands and c[i].payload==c[i+2].payload
            assert c[i].sequence.target_ids!=c[i+2].sequence.target_ids


def test_conditional_permission_conflict_and_unknown_fallback():
    from tools.probes.deep_research_v_scope import install
    core,ids,g,p,sha,pol=fixture()
    assert pol['positive_only'][0]['entries'][0]['action']=='drop'
    entries={e['mode']:e for e in pol['informative'][0]['entries']}
    assert entries[ids['note']]['action']=='drop'
    assert entries[ids['scope']]['action']=='protect_transport'
    scope=g['reserve',*CROSSED][2];note=g['reserve',*CROSSED][0]
    with core.evaluation_context():
        install(core,pol,'positive_only')
        original,selected,_,receipt=scope_view(core,scope.sequence.prompt)
        assert tuple(selected)==original and receipt['fallback_reason'] is not None
        install(core,pol,'informative')
        _,selected,_,receipt=scope_view(core,scope.sequence.prompt)
        assert receipt['scope_action']=='preserve_canonical' and ids['scope'] in selected and ids[f'cue{scope.payload}'] in selected
        _,selected,_,receipt=scope_view(core,note.sequence.prompt)
        assert receipt['scope_action']=='drop_equivalent' and len(selected)==3
        for case in (g['unknown',*CROSSED][0],g['malformed',*CROSSED][0]):
            original,selected,_,receipt=scope_view(core,case.sequence.prompt)
            assert tuple(selected)==original and receipt['fallback_reason'] is not None
        # Longer payload is not attested by the fixed DSL evidence.
        prompt=scope.sequence.prompt.replace(' }',' cue0 }')
        original,selected,_,receipt=scope_view(core,prompt)
        assert tuple(selected)==original and receipt['fallback_reason'] is not None
        nested='{ scope [ note cue0 ] } copy cue1 cue2'
        original,selected,_,receipt=scope_view(core,nested)
        assert tuple(selected)==original and receipt['fallback_reason'] is not None
    tampered=copy.deepcopy(pol['informative'][0]);tampered['entries'][1]['action']='drop'
    with pytest.raises(ValueError):validate_scope_policy(tampered,pol['informative'][1],p,sha)
    with pytest.raises(ValueError):validate_scope_policy(tampered,data_sha256(tampered),p,sha)
    # Conflicting same/different judgments from distinct bases do not authorize drop.
    c=[c for c in g['train1',*FAMILIAR] if c.mode=='note' and c.operation=='copy'][:3]
    judgments=((plain(c[0]),c[0].sequence.prompt,True),(plain(c[1]),c[1].sequence.prompt,True),
               (plain(c[2]),c[2].sequence.prompt,False))
    conflict,pin=fit_scope_policy(core,p,expected_boundary_sha256=sha,judgments=judgments)
    assert conflict['entries'][0]['action']=='conflict'


def test_native_scope_preserves_meaning_and_unsafe_collapse():
    from tools.probes.deep_research_v_scope import install
    core,ids,g,p,sha,pol=fixture()
    cases=g['reserve',*CROSSED][:4];familiar=g['reserve',*FAMILIAR][:4]
    install(core,pol,'informative');before=data_sha256(core.export_runtime_state())
    r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode='scope_gate')
    s=score_closed_loop(core,[c.sequence for c in familiar],query_preparation_mode='scope_gate')
    assert [x['research_role_boundary']['chosen_pole_sha256'] for x in r['rows']]==[x['research_role_boundary']['chosen_pole_sha256'] for x in s['rows']]
    assert r['rows'][0]['research_role_boundary']['chosen_pole_sha256']!=r['rows'][2]['research_role_boundary']['chosen_pole_sha256']
    m=score_scope(cases,r)
    assert m['protected_false_deletions']==0 and m['mode_distinct_poles']==2
    assert audit_protected_content(cases,r,ids)['protected_content_missing']==0
    z=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode='role_marker')
    assert score_scope(cases,z)['protected_false_deletions']==2
    assert score_scope(cases,z)['mode_pair_collapsed']==2
    assert audit_protected_content(cases,z,ids)['protected_content_missing']==2
    assert data_sha256(core.export_runtime_state())==before


def test_matched_familiar_capture_and_research_guard():
    from tools.probes.deep_research_v_scope import install
    core,_,g,_,_,pol=fixture()
    training=g['train1',*FAMILIAR][:4]
    install(core,pol,'positive_only')
    a=[capture_training_sequence(core,x.sequence,query_preparation_mode='scope_gate') for x in training]
    install(core,pol,'informative')
    b=[capture_training_sequence(core,x.sequence,query_preparation_mode='scope_gate') for x in training]
    assert all(torch.equal(x.features,y.features) and x.physical_ticks==y.physical_ticks for x,y in zip(a,b))
    before=data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError,match='read-only'):
        core.pure_neural_generate_response(training[0].sequence.prompt,max_tokens=1,query_preparation_mode='scope_gate',release_adaptation=False)
    assert data_sha256(core.export_runtime_state())==before
    with pytest.raises(ValueError,match='research-only'):
        core.train_wave_with_neuromodulator_reward([],query_preparation_mode='scope_gate')
