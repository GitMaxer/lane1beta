from dataclasses import replace
import pytest
import torch

from ziwago.research.scope_coverage import expanded_panel
from ziwago.research.scope_inventory import FAMILIAR
from ziwago.research.active_coverage import ARMS,input_options,select_inputs,capture_with_cost,_gain
from ziwago.organism.trainer_handoff import data_sha256


def fixture(seed=117):
    from tools.probes.deep_research_v_scope import make_core,configure,install
    ids,_,base,g=expanded_panel(seed)
    core=make_core(seed,ids);_,_,_,_,_,policies=configure(core,ids,base,seed);install(core,policies,'informative')
    return core,g


def test_equal_budget_target_free_selection_and_direction_coverage():
    core,g=fixture();pool=g['train1',*FAMILIAR];opts=input_options(pool)
    before=data_sha256(core.export_runtime_state())
    for arm in ARMS:
        r=select_inputs(core,opts,arm=arm,seed=117,stage=1)
        rep=r['report']
        assert rep['selected_count']==(88 if arm=='full' else 44)
        assert rep['selector_physical_ticks']==0 and data_sha256(core.export_runtime_state())==before
        if arm in ('structured','doptimal','full'):assert rep['orientation_cells']==44
        if arm=='sparse':assert rep['orientation_cells']==22
        assert rep['geometry_vectors']==(88 if arm in ('doptimal','full') else 44)
        # One of two orientations per operation for each half-budget block.
        chosen=[o for o in opts if o.case_id in set(r['selected_ids'])]
        for block in {o.block for o in opts}:
            for mode in ('note','scope'):
                for op in ('copy','swap'):
                    assert sum(o.block==block and o.mode==mode and o.operation==op for o in chosen)==(2 if arm=='full' else 1)
    # Changing synthetic targets has no effect on the input-only view.
    changed=[replace(c,sequence=replace(c.sequence,target_ids=(1,2,31))) for c in pool]
    assert input_options(changed)==opts
    a=select_inputs(core,opts,arm='doptimal',seed=117,stage=1)
    b=select_inputs(core,input_options(changed),arm='doptimal',seed=117,stage=1)
    assert a['selected_ids']==b['selected_ids'] and torch.equal(a['gram'],b['gram'])


def test_logdet_lemma_and_prior_guard():
    gen=torch.Generator().manual_seed(7);z=torch.randn(2,5,generator=gen,dtype=torch.float64)
    x=torch.randn(5,5,generator=gen,dtype=torch.float64);a=x.T@x+torch.eye(5,dtype=torch.float64)
    expected=float(torch.linalg.slogdet(a+z.T@z).logabsdet-torch.linalg.slogdet(a).logabsdet)
    assert _gain(a,z)==pytest.approx(expected,abs=1e-10)
    core,g=fixture()
    opts=input_options(g['train1',*FAMILIAR]);r=select_inputs(core,opts,arm='structured',seed=117,stage=1)
    bad=r['gram'].clone();bad[0,1]+=1
    with pytest.raises(ValueError):select_inputs(core,opts,arm='doptimal',seed=117,stage=2,prior=bad)
    q=select_inputs(core,input_options(g['train2',*FAMILIAR]),arm='doptimal',seed=117,stage=2,prior=r['gram'])
    assert q['report']['logdet_gain']>0


def test_exploratory_prefill_cost_is_charged_and_owner_restored():
    core,g=fixture();before=data_sha256(core.export_runtime_state());c=g['train1',*FAMILIAR][0]
    r,cost=capture_with_cost(core,c.sequence)
    assert cost['exploratory_ticks']>0 and cost['teacher_ticks']==r.physical_ticks
    assert cost['physical_acquisition_ticks']==sum((cost['teacher_ticks'],cost['exploratory_ticks']))
    assert data_sha256(core.export_runtime_state())==before
    assert 'pure_neural_generate_response' not in vars(core)
