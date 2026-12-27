"""Family-heldout signed-direction diagnostics and ordered scope contracts."""
import numpy as np
import pytest
import torch

from tools.probes.cam_direction_coherence import coherence,difference
from tools.probes.cam_native_phase10 import fresh_inventory
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial,record_training_preparation
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.research.cam_yoked_training import training_manifest

def r(i,f,d,group='train'):
    return dict(pair_id=i,family_id=f,group=group,stages={'x':d})


def test_family_balanced_and_reserve_independent():
    rows=[r('a1','a',[2,0]),r('a2','a',[1,0]),r('b','b',[0,3]),r('f','f',[1,1],'fresh')]
    a=coherence(rows,'x')
    assert a['resultant']==pytest.approx(2**-.5)
    assert a['fit_direction']==pytest.approx([2**-.5,2**-.5])
    assert a['groups']['fresh']['positive']==1
    assert a['groups']['train']['positive']==0 # both axes orthogonal under LOFO.
    b=coherence(rows[:-1]+[r('f','f',[-1,-1],'fresh')],'x')
    assert a['fit_direction']==b['fit_direction'] and b['groups']['fresh']['positive']==0
    assert a['sign_flip_control']['patterns']==4


def test_cancellation_and_missing_not_forged_direction():
    result=coherence([r('a','a',[1,0]),r('b','b',[-1,0]),r('z','z',[0,0],'fresh'),r('m','m',None,'fresh')],'x')
    assert result['resultant']==0. and result['fit_direction'] is None
    assert result['groups']['fresh']['observed']==1 and result['groups']['fresh']['scored']==0
    assert result['groups']['fresh']['positive']==0 and result['groups']['fresh']['mean_cosine'] is None
    assert result['sign_flip_control']['tail_ge_observed']==4


def test_leave_family_out_excludes_all_forms_and_no_leakage():
    rows=[r('a1','a',[1,0]),r('a2','a',[1,0]),r('b','b',[-1,0]),r('c','c',[-1,0])]
    a=coherence(rows,'x')
    for row in a['rows'][:2]:assert row['cosine']==pytest.approx(-1)
    with pytest.raises(ValueError):coherence(rows+[r('f','a',[1,0],'fresh')],'x')
    with pytest.raises(ValueError):coherence(rows+[r('a1','f',[1,0],'fresh')],'x')


def test_difference_shape_and_missing():
    assert difference(None,np.ones(2)) is None
    assert np.array_equal(difference([2.,1.],[1.,2.]),[1.,-1.])
    with pytest.raises(ValueError):difference([1,2],[1])
    with pytest.raises(ValueError):difference([float('nan')],[1])


def test_fresh_prompt_inventory_distinct_from_previous():
    from tools.probes.cam_native_phase9 import inventory
    _,_,old=inventory();new=fresh_inventory()
    assert len(new)==4 and len({p.family_id for p in new})==4
    assert not {p.stop.prompt for p in old}&{p.stop.prompt for p in new}


def test_ordered_training_rejects_compounded_tangent(tiny):
    c=configure(tiny,True);p=[TokenizedDialogPair('train',[1,3],[2])];before=sha(c)
    with pytest.raises(ValueError):
        with training_transport_trial(c,policy=ContextTransport('residual',1.),train_pairs=p,
             training_sha256=training_manifest(p,['spiking'],1,'consistent'),anchor_sha256=before,
             source_sha256=runtime_source_sha256(),disposable=True,query_mode='consistent'):pass
    assert sha(c)==before


def test_ordered_generation_requires_detailed_evidence():
    from ziwago.evaluation.native_generation_probe import GenerationCase
    c=GenerationCase('c','f','q',('a',))
    with pytest.raises(ValueError):run_native_generation_probe(object(),[c],query_preparation_mode='consistent')
    with pytest.raises(ValueError):run_native_generation_probe(object(),[c],query_preparation_mode='phase',detailed_delivery=True)


def test_prep_observer_without_scope_inert():
    x=torch.ones(64);assert record_training_preparation(object(),x,x) is None


def test_svd_distinguishes_axis_energy_from_signed_agreement():
    a=coherence([r('a','a',[1,0]),r('b','b',[-1,0]),r('f','f',[1,0],'fresh')],'x')
    assert a['factor']['top_energy_fraction']==pytest.approx(1.)
    assert a['factor']['oriented_top_axis'] is None # one axis, no consistent sign
    assert a['groups']['fresh']['factor_scored']==0
    b=coherence([r('a','a',[1,0]),r('b','b',[2,0]),r('f','f',[1,0],'fresh')],'x')
    assert b['factor']['oriented_top_axis']==pytest.approx([1.,0.])
    assert b['groups']['fresh']['factor_positive']==1


def test_actual_ordered_control_rotates_prep_not_answer_and_restores():
    import random
    from tools.probes.cam_native_phase6 import _build_forks
    from ziwago.research.cam_context_transport import context_transport_trial
    from ziwago.research.cam_stepwise import _identity
    from ziwago.evaluation.native_generation_probe import GenerationCase
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        core,*_=_build_forks(17);before=_identity(core);q={}
        case=GenerationCase('c','f','cuefam1 halt basal dendrites',('basal',))
        for mode in ('consistent','angle_control'):
            with context_transport_trial(core,ContextTransport()) as trace:
                receipt=run_native_generation_probe(core,[case],max_tokens=1,detailed_delivery=True,release_adaptation=True,query_preparation_mode=mode)
            assert receipt['query_preparation_mode']==mode and receipt['rows'][0]['native_surface_verified']
            assert _identity(core)==before
            q[mode]=trace['queries'][0]
        a,b=q['consistent'],q['angle_control']
        assert torch.equal(a['chosen_answer_query'],b['chosen_answer_query'])
        assert torch.equal(a['actual_prep_input'],a['chosen_answer_query'])
        assert not torch.equal(b['actual_prep_input'],b['chosen_answer_query'])
        native=torch.nn.functional.normalize(a['native_poles'][0],dim=0)
        assert torch.dot(native,a['actual_prep_input']).item()==pytest.approx(torch.dot(native,b['actual_prep_input']).item(),abs=1e-6)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)
