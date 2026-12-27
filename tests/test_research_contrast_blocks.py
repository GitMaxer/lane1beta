from dataclasses import replace
from itertools import combinations
import pytest

from ziwago.research.scope_coverage import expanded_panel
from ziwago.research.scope_inventory import FAMILIAR,CROSSED
from ziwago.research.active_coverage import input_options
from ziwago.research.contrast_blocks import exact_block_choice,objective,select_blocks,closure_metrics
from ziwago.organism.trainer_handoff import data_sha256


def test_exact_graph_objective_enumerates_all_feasible_choices():
    atoms={0:(0,1,2),1:(1,2,3),2:(3,4,5),3:(0,4,5)}
    f,p,n=exact_block_choice(atoms,full_count=1,partial_count=1)
    assert n==12
    d={i:0 for i in range(6)}
    score=objective(atoms,f,p,d,set())[0]
    assert score==max(objective(atoms,(i,),(j,),d,set())[0] for i in atoms for j in atoms if i!=j)
    with pytest.raises(ValueError):exact_block_choice(atoms,full_count=4,partial_count=1)


def fixture(seed=127):
    from tools.probes.deep_research_v_scope import make_core,configure,install
    ids,_,base,g=expanded_panel(seed);core=make_core(seed,ids);_,_,_,_,_,p=configure(core,ids,base,seed);install(core,p,'informative')
    return core,g


def test_complete_and_hybrid_budget_graph_and_target_free_view():
    from tools.probes.deep_research_v_contrast_blocks import ARMS,select
    core,g=fixture();pool=g['train1',*FAMILIAR];opts=input_options(pool)
    before=data_sha256(core.export_runtime_state());expected={
        'dispersed_doptimal':(0,11,44),'complete_random':(5,1,44),'complete_graph':(5,1,44),'hybrid_graph':(2,7,44),'full':(11,0,88)}
    for arm in ARMS:
        ids,state,geo,r=select(core,opts,arm,127,1,None,None)
        assert (r['complete_blocks'],r['partial_blocks'],len(ids))==expected[arm]
        assert r['selector_physical_ticks']==0 and data_sha256(core.export_runtime_state())==before
        if arm in ('complete_graph','hybrid_graph','full','dispersed_doptimal'):
            assert r['graph']['current_atom_coverage']==11
        if arm=='complete_graph':
            assert r['graph']['full_anchor_atoms']==11
            assert r['enumerated_choices']==2772
        if arm=='hybrid_graph':assert r['enumerated_choices']==1980
    changed=[replace(c,sequence=replace(c.sequence,target_ids=(1,2,31))) for c in pool]
    assert input_options(changed)==opts
    r=select_blocks(core,opts,arm='complete_graph',seed=127,stage=1)
    q=select_blocks(core,input_options(changed),arm='complete_graph',seed=127,stage=1)
    assert r['selected_ids']==q['selected_ids'] and r['state']==q['state']
    broken={**r['state'],'nodes':(1,)}
    with pytest.raises(ValueError):select_blocks(core,opts,arm='complete_graph',seed=127,stage=2,prior=broken)


def test_complete_block_closure_never_counts_partial_family():
    core,g=fixture()
    from ziwago.research.native_continual import score_closed_loop
    cases=g['reserve',*CROSSED][:4]+g['reserve',*CROSSED][44:48]
    r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode='scope_gate')
    assert closure_metrics(cases,r)['complete_blocks']==1
    assert closure_metrics(cases,r)['orientation_pairs']==4
    with pytest.raises(ValueError):closure_metrics(cases[:-1],{**r,'rows':r['rows'][:-1]})
