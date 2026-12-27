"""Numerical necessity witnesses and actual native read/rollback tests."""
from dataclasses import replace
import random
import numpy as np
import pytest
import torch

from tools.probes.nightlab_round15_speech_margin import (
    CAP,CONTENT,EOS,VOCAB,pair_geometry,joint_certificate,normalized_candidate,score_report)
from tools.probes.nightlab_round13_teacher_alignment import owner,cases,capture,WORDS
from ziwago.organism.trainer_handoff import data_sha256


@pytest.fixture(autouse=True)
def restore_rng():
    py=random.getstate();np_rng=np.random.get_state();t=torch.random.get_rng_state()
    yield
    random.setstate(py);np.random.set_state(np_rng);torch.random.set_rng_state(t)


def test_identical_cross_label_reads_have_zero_pair_margin_ceiling():
    x=np.array([[1.,0.],[1.,0.]])
    r=pair_geometry(x,np.array([CONTENT[0],CONTENT[1]]))[0]
    assert r['lower']==0 and r['upper']<1e-10
    assert .1 in r['infeasible_at'] and r['independently_rechecked']


def test_separated_reads_pair_margin_exact_and_eos_distinguished():
    x=np.array([[1.,0.],[-1.,0.]])
    r=pair_geometry(x,np.array([CONTENT[0],EOS]))[0]
    assert r['pair_type']=='content_vs_eos'
    assert r['lower']==pytest.approx(2*CAP,abs=1e-9)
    assert r['upper']==pytest.approx(2*CAP,abs=1e-9)


def test_joint_conflicting_reads_infeasible_even_full_delta_radius():
    x=np.array([[1.,0.],[1.,0.]])
    y=np.array([CONTENT[0],EOS])
    w=np.zeros((2,VOCAB));w[0,:]=1
    r=joint_certificate(x,y,w,selection='full',radius=2*CAP*np.sqrt(VOCAB),required=.1)
    assert r['status']=='NUMERICAL_INFEASIBILITY_WITNESS'
    assert r['absolute_common_margin_upper']<.1
    assert r['independently_rechecked']


def test_offline_candidate_retains_every_untrained_column_and_eos_when_excluded():
    gen=torch.Generator().manual_seed(7)
    base=torch.nn.functional.normalize(torch.randn(16,VOCAB,generator=gen),dim=0)
    x=torch.randn(8,16,generator=gen)
    y=torch.tensor([CONTENT[0],CONTENT[1],CONTENT[2],CONTENT[3],EOS,EOS,EOS,EOS])
    before=base.clone()
    content,touched=normalized_candidate(base,x,y,include_eos=False)
    assert touched==list(CONTENT)
    assert torch.equal(content[:,EOS],base[:,EOS])
    both,touched=normalized_candidate(base,x,y,include_eos=True)
    assert touched==sorted((*CONTENT,EOS))
    assert torch.equal(base,before)
    assert torch.allclose(both.norm(dim=0),torch.ones(VOCAB),atol=2e-6,rtol=0.)
    assert all(torch.equal(both[:,i],base[:,i]) for i in range(VOCAB) if i not in touched)
    # Dev data does not enter the fit function; scores use all 32 columns.
    report=score_report(x,y,torch.tensor([0]*4+[1]*4),torch.ones(8,dtype=torch.bool),both)
    assert report['content']['total']==4 and report['termination']['total']==4


def test_actual_native_pair_read_and_candidate_never_installed():
    core=owner(19);before=data_sha256(core.export_runtime_state())
    w=core.spiking_language_loop.w_projector.detach().clone()
    c0,c1=cases()[:2]
    rows0,_,_=capture(core,c0,True);rows1,_,_=capture(core,c1,True)
    obs=rows0+rows1
    x=torch.stack([r['read'] for r in obs]);y=torch.tensor([WORDS[c0.response],EOS,WORDS[c1.response],EOS])
    pairs=pair_geometry(x.numpy(),y.numpy())
    candidate,touched=normalized_candidate(w,x,y,include_eos=True)
    for p in pairs:
        a,b=p['tokens'];ix=p['positions'];sign=torch.where(y[ix]==a,1.,-1.).double()
        margin=float(((x[ix].double()@(candidate[:,a]-candidate[:,b]).double())*sign).min())
        assert margin<=p['upper']+1e-7
    assert data_sha256(core.export_runtime_state())==before
    assert torch.equal(core.spiking_language_loop.w_projector,w)


def test_pair_simplex_lifts_to_full_registered_vocabulary():
    x=np.array([[1.,0.],[1.,0.],[0.,1.],[-1.,0.]])
    y=np.array([CONTENT[0],CONTENT[1],EOS,EOS])
    w=np.zeros((2,VOCAB));w[0,:]=1
    pair=next(p for p in pair_geometry(x,y) if p['tokens']==list(CONTENT[:2]))
    r=joint_certificate(x,y,w,selection='full',radius=2*CAP*np.sqrt(VOCAB),required=.1,pair_witness=pair)
    assert r['status']=='NUMERICAL_INFEASIBILITY_WITNESS'
    assert r['absolute_common_margin_upper']<.1
    assert r['independently_rechecked']
    eos_pair=next(p for p in pair_geometry(x,y) if EOS in p['tokens'])
    with pytest.raises(ValueError,match='outside declared'):
        joint_certificate(x,y,w,selection='content_pair',radius=2*CAP*np.sqrt(VOCAB),pair_witness=eos_pair)


def test_malformed_float_labels_are_not_silently_truncated():
    x=np.array([[1.,0.],[-1.,0.]])
    y=np.array([float(CONTENT[0])+0.5,float(EOS)])
    with pytest.raises(ValueError,match='invalid declared'):
        pair_geometry(x,y)
    with pytest.raises(ValueError,match='invalid declared'):
        joint_certificate(x,y,np.ones((2,VOCAB)))
