"""Explicit compact sufficient-statistics codec; no native policy change."""
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.organism.trainer_handoff import data_sha256


def loop(ids=(17,29,43,51), width=3):
    return SimpleNamespace(token_ids=list(ids),d_features=width,
                           w_projector=torch.zeros(width,len(ids)))


def fit():
    p=LocalProjector(3,(17,29,43,51),ridge=.07)
    p.observe_batch(torch.tensor([[1.,-2.,3.],[.5,1.,2.]]),
                    torch.tensor([17,43]),torch.ones(2,dtype=torch.bool))
    return p


def exact(a,b):
    assert a.keys()==b.keys()
    assert data_sha256(a)==data_sha256(b)
    for key in ('gram','cross','counts'):
        assert torch.equal(a[key].contiguous().view(torch.uint8),b[key].contiguous().view(torch.uint8))


def test_exact_sparse_disk_receipt_prefix_resume_and_future_updates():
    p=fit();p.cross[0,0]=-0.;p.gram[0,1]=p.gram[1,0]=-0.
    dense=p.state_dict();packed=p.export_compact_state()
    assert packed['active_columns'].tolist()==[0,2]
    assert packed['cross_support'].shape==(3,2)
    assert torch.signbit(packed['cross_support'][0,0])
    box=BytesIO();torch.save(packed,box);box.seek(0)
    checkpoint=torch.load(box,weights_only=True)
    q=LocalProjector.from_compact_state(loop(),checkpoint,pending=True)
    exact(dense,q.state_dict())
    assert q.gram.data_ptr()!=checkpoint['gram'].data_ptr()
    # Checkpoint shares no data with live owner, and restores independent data.
    for key in ('gram','cross_support','counts_support'):packed[key].zero_()
    exact(dense,p.state_dict()); exact(dense,q.state_dict())
    wide=loop((17,29,43,51,61))
    a=LocalProjector.resume(wide,dense,pending=True)
    b=LocalProjector.from_compact_state(wide,checkpoint,pending=True)
    exact(a.state_dict(),b.state_dict())
    for x in (a,b):
        x.observe_batch(torch.tensor([[1.,2.,3.],[-1.,2.,3.]]),
                        torch.tensor([29,61]),torch.ones(2,dtype=torch.bool))
    exact(a.state_dict(),b.state_dict())
    wa,wb=loop(wide.token_ids),loop(wide.token_ids)
    a.commit(wa,require_full_support=False);b.commit(wb,require_full_support=False)
    assert torch.equal(wa.w_projector.contiguous().view(torch.uint8),wb.w_projector.contiguous().view(torch.uint8))


@pytest.mark.parametrize('bad', ['fractional','float_integer','bool','duplicate','out_of_range','negative','unsorted','counts_negative','counts_zero','counts_float','cross_nan','bad_gram','extra','bad_schema','bad_ridge','bad_id','bad_width'])
def test_validate_before_materializing_dense_owner(bad,monkeypatch):
    state=fit().export_compact_state();target=loop();before=target.w_projector.clone()
    if bad=='fractional':state['active_columns']=torch.tensor([.2,2.])
    if bad=='float_integer':state['active_columns']=torch.tensor([0.,2.])
    if bad=='bool':state['active_columns']=torch.tensor([False,True])
    if bad=='duplicate':state['active_columns']=torch.tensor([0,0])
    if bad=='out_of_range':state['active_columns']=torch.tensor([0,4])
    if bad=='negative':state['active_columns']=torch.tensor([-1,2])
    if bad=='unsorted':state['active_columns']=torch.tensor([2,0])
    if bad=='counts_negative':state['counts_support'][0]=-1
    if bad=='counts_zero':state['counts_support'][0]=0
    if bad=='counts_float':state['counts_support']=state['counts_support'].double()
    if bad=='cross_nan':state['cross_support'][0,0]=float('nan')
    if bad=='bad_gram':state['gram'][1,0]+=1
    if bad=='extra':state['retention']={}
    if bad=='bad_schema':state['schema']='wrong'
    if bad=='bad_ridge':state['ridge']=10**1000
    if bad=='bad_id':state['ids'][0]=17.0
    if bad=='bad_width':target.d_features=4
    def allocate(*args,**kwargs):raise AssertionError('allocated before validation')
    monkeypatch.setattr(LocalProjector,'__init__',allocate)
    with pytest.raises(ValueError):LocalProjector.from_compact_state(target,state,pending=True)
    assert torch.equal(target.w_projector,before)


@pytest.mark.parametrize('damage', ['unsupported_value','unsupported_negative_zero','negative_count','nan','constrained','retained'])
def test_export_rejects_nonlossless_or_protected_state(damage):
    p=fit()
    if damage=='unsupported_value':p.cross[0,1]=1e-300
    if damage=='unsupported_negative_zero':p.cross[0,1]=-0.
    if damage=='negative_count':p.counts[1]=-1
    if damage=='nan':p.cross[0,1]=float('nan')
    if damage=='constrained':p.restrict_rows(torch.zeros(3,4),torch.tensor([True,False,True]))
    if damage=='retained':p.retention={}
    before=data_sha256(p.state_dict())
    with pytest.raises(ValueError):p.export_compact_state()
    assert data_sha256(p.state_dict())==before


def test_empty_and_full_support_follow_dense_pending_contract():
    target=loop()
    p=LocalProjector(3,target.token_ids)
    empty=p.export_compact_state();assert empty['cross_support'].shape==(3,0)
    with pytest.raises(ValueError):LocalProjector.from_compact_state(target,empty)
    exact(p.state_dict(),LocalProjector.from_compact_state(target,empty,pending=True).state_dict())
    p.observe_batch(torch.ones(4,3),torch.tensor(target.token_ids),torch.ones(4,dtype=torch.bool))
    exact(p.state_dict(),LocalProjector.from_compact_state(target,p.export_compact_state()).state_dict())


def test_actual_native_prefill_features_dense_and_compact_commit_and_free_generation():
    from nightlab_native_fixtures import owner
    from tools.probes.native_full_vocab_retention import first_prefill,generation
    core=owner(29);before=data_sha256(core.export_runtime_state());l=core.spiking_language_loop
    p=LocalProjector(l.d_features,l.token_ids,ridge=.07)
    try:
        for prompt,target in [('alpha gives beta query agent',1),('gamma gives delta query agent',3)]:
            with core.evaluation_context():
                with first_prefill(core) as rows:
                    generation(core,prompt,recovery=0,release=False,max_tokens=1)
                assert len(rows)==1 and rows[0][-1]
                x=rows[0][-2]
                assert p.observe_batch(x[None],torch.tensor([target]),torch.ones(1,dtype=torch.bool))==1
            assert data_sha256(core.export_runtime_state())==before
        a=LocalProjector.resume(l,p.state_dict(),pending=True)
        b=LocalProjector.from_compact_state(l,p.export_compact_state(),pending=True)
        exact(a.state_dict(),b.state_dict())
        results=[]
        for candidate in (a,b):
            with core.evaluation_context():
                l=core.spiking_language_loop
                candidate.commit(l,require_full_support=False)
                weight=data_sha256(l.w_projector)
                result=generation(core,'alpha gives beta query agent',recovery=0,release=False,max_tokens=2)
                result.pop('latency_ms',None)
                results.append((weight,data_sha256(result),data_sha256(core.export_runtime_state())))
            assert data_sha256(core.export_runtime_state())==before
        assert results[0]==results[1]
    finally:core.close()


def test_sparse_checkpoint_payload_reduction_preserves_complete_dense_statistics():
    p=LocalProjector(32,tuple(range(4096)))
    p.observe_batch(torch.ones(4,32),torch.tensor([2,4,8,16]),torch.ones(4,dtype=torch.bool))
    dense=p.state_dict();packed=p.export_compact_state()
    sizes=[]
    for state in (dense,packed):
        box=BytesIO();torch.save(state,box);sizes.append(box.tell())
    assert sizes[1]<sizes[0]/10
    exact(dense,LocalProjector.from_compact_state(loop(p.ids,32),packed,pending=True).state_dict())
