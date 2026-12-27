"""Phase IX training-only context scope and matched rehearsal contracts."""
import random
import numpy as np
import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import (training_transport_trial,admit_transport_wave,begin_training_query,
    transport_training_poles,finish_training_query)
from ziwago.research.cam_yoked_training import training_manifest
from tools.probes.cam_native_phase9 import inventory,rehearsal_inventory,curriculum,_same_exposure


def test_default_and_foreign_owner_are_inert():
    raw=torch.tensor([1.,0.]);poles=[torch.tensor([0.,1.])];other=object()
    assert transport_training_poles(other,raw,poles,'native',False) is poles
    assert begin_training_query(other,0,[1],raw) is None
    assert finish_training_query(other,raw) is None
    assert admit_transport_wave(other,[],[],1,'native') is None


@pytest.mark.parametrize('bad',[{'disposable':False},{'source_sha256':'0'*64},{'anchor_sha256':'0'*64},{'policy':ContextTransport('raw')}])
def test_exact_scope_admission_guards(tiny,bad):
    c=configure(tiny,True);p=[TokenizedDialogPair('train',[1,3],[2])]
    args=dict(policy=ContextTransport('residual',1.),train_pairs=p,training_sha256=training_manifest(p,['spiking'],1,'native'),
              anchor_sha256=sha(c),source_sha256=runtime_source_sha256(),disposable=True)
    with pytest.raises(ValueError):
        with training_transport_trial(c,**(args|bad)):pass


def test_manifest_mismatch_precedes_mutation_and_eval_refused(tiny):
    c=configure(tiny,True);p=[TokenizedDialogPair('train',[1,3],[2])];before=sha(c)
    kw=dict(policy=ContextTransport('residual',1.),train_pairs=p,training_sha256=training_manifest(p,['spiking'],1,'native'),
            anchor_sha256=before,source_sha256=runtime_source_sha256(),disposable=True)
    with pytest.raises(ValueError,match='manifest'):
        with training_transport_trial(c,**kw):
            c.train_wave_with_neuromodulator_reward([TokenizedDialogPair('other',[1,3],[2])],training_modules=['spiking'])
    assert sha(c)==before
    with pytest.raises(RuntimeError,match='training'):
        with training_transport_trial(c,**kw):
            transport_training_poles(c,torch.ones(64),[torch.ones(64)],'native',False)
    assert sha(c)==before


def test_counterbalanced_and_rehearsal_equal_positions():
    from tools.probes.cam_native_phase6 import _build_forks
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:c,old,dev,reserve,_=_build_forks(17)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)
    wave,probe,fresh=inventory()
    assert len(wave)==12 and len(probe)==6 and len(fresh)==4
    for i in range(6):
        a,b=wave[2*i:2*i+2]
        assert a.family_id==b.family_id
        assert a.stop.prompt.split()[1] in ('halt','done')
        assert b.stop.prompt.split()[-1] in ('halt','done')
        assert a.stop.prompt.split()[1]!=b.stop.prompt.split()[-1]
    rehearsed=rehearsal_inventory(c,wave,old)
    assert sum(p in old for p in rehearsed)==4 and all(p in rehearsed for p in probe)
    a,_=curriculum(c,wave,1,'ordinary');b,_=curriculum(c,rehearsed,1,'rehearsal')
    assert [len(x.response_ids) for x in a()]==[len(x.response_ids) for x in b()]
    assert not {tuple(c.encode_text(y.prompt)) for x in fresh for y in (x.stop,x.go)}&{tuple(c.encode_text(y.prompt)) for x in wave+old+dev+reserve for y in (x.stop,x.go)}


def test_mismatched_clock_rejected():
    q=dict(tick_before=1,tick_after=2)
    a=dict(physical_ticks=3,physical_receipts=[dict(frame_tick_ids=[3,4])],query_receipts=[q])
    _same_exposure(a,a)
    with pytest.raises(RuntimeError):_same_exposure(a,a|dict(query_receipts=[q|dict(tick_after=3)]))


def test_retention_paired_event_loss_not_forged_margin():
    from tools.probes.cam_native_phase9 import retention_delta
    def group(ok,event,margin):
        row=dict(position=0,target=1,eventful=event,margin=margin)
        return dict(free_case_receipts=[dict(case_id='c',completed_correct=ok,observed_output='a' if ok else '')],
                    conditional=dict(rows=[dict(pair_id='p',stop=[row],go=[row])]))
    r=retention_delta(group(True,True,.2),group(False,False,None))
    assert r['free_lost']==1 and r['event_lost']==2 and r['both_eventful']==0
    assert r['mean_margin_delta'] is None and r['margin_correct_lost']==0
