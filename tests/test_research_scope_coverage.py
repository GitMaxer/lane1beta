from dataclasses import replace
from types import SimpleNamespace
import hashlib

import pytest
import torch

from ziwago.research.scope_coverage import expanded_panel,matched_receipts,fit_coverage_arms,feature_geometry,teacher_geometry
from ziwago.research.scope_inventory import FAMILIAR,CROSSED
from ziwago.research.native_continual import TrainingCapture,feature_coordinates,capture_training_sequence
from ziwago.organism.trainer_handoff import data_sha256


def test_expanded_panel_exact_directed_coverage_no_effective_pair_leakage():
    ids,offsets,base,g=expanded_panel(107)
    assert len(base['train1',*FAMILIAR])==44 and len(g['train1',*FAMILIAR])==88
    sets=[]
    for group in ('train1','train2','train3','development','reserve'):
        cases=g[group,*FAMILIAR]
        assert len({c.sequence.prompt for c in cases})==88
        effective=lambda c:c.operands if c.mode=='note' else (c.operands[0],c.payload)
        for mode in ('note','scope'):
            pairs={effective(c) for c in cases if c.mode==mode}
            assert len(pairs)==22 and all(p[::-1] in pairs for p in pairs)
        sets.append({tuple(sorted(effective(c))) for c in cases})
        sparse=[c for c in cases if c.family%2==0]
        assert len(sparse)==44
        assert {c.sequence.prompt for c in sparse}=={c.sequence.prompt for c in base[group,*FAMILIAR]}
    assert sum(map(len,sets))==len(set.union(*sets))==55


def toy():
    _,_,_,g=expanded_panel(107);cases=g['train1',*FAMILIAR][:4]+g['train1',*FAMILIAR][44:48]
    loop=SimpleNamespace(architecture_id='coverage-toy',d_features=6,token_ids=list(range(32)),w_projector=torch.zeros(6,32))
    gen=torch.Generator().manual_seed(7);captures=[]
    for c in cases:
        features=torch.randn(3,6,generator=gen)
        captures.append(TrainingCapture(c.sequence.case_id,c.sequence.family_id,c.sequence.split,
            hashlib.sha256(c.sequence.case_id.encode()).hexdigest(),tuple(loop.token_ids),feature_coordinates(loop),
            features,torch.tensor(c.sequence.target_ids),3,9,0))
    return loop,cases,captures


def test_mass_only_is_same_objective_not_fake_capture_duplication():
    loop,cases,captures=toy();before=loop.w_projector.clone()
    bound=matched_receipts(cases,captures,loop);arms=fit_coverage_arms(loop,bound)
    sparse=[r for c,r in bound if c.family%2==0]
    x=torch.cat([r.features for r in sparse]).double()
    y=torch.nn.functional.one_hot(torch.cat([r.targets for r in sparse]),32).double()
    direct=torch.linalg.solve(2*x.T@x+.001*torch.eye(6,dtype=torch.float64),2*x.T@(y-1/32))
    assert torch.allclose(arms['shared_sparse_mass']['shared'],direct.float(),atol=1e-5,rtol=1e-5)
    assert torch.equal(loop.w_projector,before)
    geo=feature_geometry(bound);teacher=teacher_geometry(loop,bound,arms)
    assert 0<=geo['subspace_overlap']<=1.00000001
    assert geo['aligned_mode_pairs']==4 and len(geo['positions'])==3
    assert teacher['full:note']['shared']['rows']==12
    assert teacher['sparse:note']['mass_only']['rows']==6
    with pytest.raises(ValueError):matched_receipts(cases,captures[:-1],loop)
    with pytest.raises(ValueError):matched_receipts(cases,[replace(captures[0],family_id='bad')]+captures[1:],loop)
    with pytest.raises(ValueError):fit_coverage_arms(loop,bound[:-1])


def test_native_isolated_panel_is_only_offline_comparator():
    from tools.probes.deep_research_v_scope import make_core,configure,install
    from tools.probes.deep_research_v_coverage import evaluate
    ids,_,base,g=expanded_panel(107);core=make_core(107,ids)
    _,_,_,_,_,p=configure(core,ids,base,107);install(core,p,'informative')
    cases=g['train1',*FAMILIAR][:4]+g['train1',*FAMILIAR][44:48]
    captures=[capture_training_sequence(core,c.sequence,query_preparation_mode='scope_gate') for c in cases]
    loop=core.spiking_language_loop;before=data_sha256(core.export_runtime_state())
    arms=fit_coverage_arms(loop,matched_receipts(cases,captures,loop))
    assert data_sha256(core.export_runtime_state())==before
    reserve=g['reserve',*CROSSED][:4]+g['reserve',*CROSSED][44:48]
    r=evaluate(core,reserve,arms['isolated_full'])
    assert r['cases']==8 and r['physical_ticks']>0
    assert r['scope_metrics']['by_mode']['note']['cases']==4 and r['scope_metrics']['by_mode']['scope']['cases']==4
    assert r['scope_metrics']['protected_false_deletions']==0
    assert not r['release_permitted']
