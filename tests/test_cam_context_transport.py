"""Phase VII native context transport geometry and exact same-state controls."""
import math
import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha
from ziwago.research.cam_context_transport import (ContextTransport,tangent_transport,compare_vectors,
    context_transport_trial,begin_query,transport_poles,finish_query,transport_mesh)


@pytest.mark.parametrize('bad',[{'mode':'unknown'},{'mode':'native','gain':1},{'mode':'residual','gain':True},
                                {'mode':'residual','gain':1.1},{'mode':'residual','gain':float('nan')}, {'mode':'raw','gain':.1}])
def test_invalid_context_transport(bad):
    with pytest.raises(ValueError):ContextTransport(**bad)


def test_tangent_residual_preserves_native_direction_and_bounded_angle_control():
    n=torch.tensor([1.,0.,0.,0.],dtype=torch.float64);u=torch.tensor([.6,.8,0.,0.],dtype=torch.float64)
    assert tangent_transport(n,u,ContextTransport()) is n
    assert tangent_transport(n,u,ContextTransport('residual',0)) is n
    x=tangent_transport(n,u,ContextTransport('residual',1.));y=tangent_transport(n,u,ContextTransport('angle_control',1.))
    assert float(x.norm())==pytest.approx(1) and float(y.norm())==pytest.approx(1)
    assert float(torch.dot(n,x))==pytest.approx(float(torch.dot(n,y)),abs=1e-12)
    assert float(torch.dot(n,x))>=math.cos(math.atan(1))
    assert not torch.equal(x,y)
    assert torch.allclose(tangent_transport(n,u,ContextTransport('raw')),u)
    assert torch.allclose(tangent_transport(n,n,ContextTransport('residual',1.)),n)


@pytest.mark.parametrize('raw',[torch.zeros(3),torch.tensor([float('nan'),0.]),torch.tensor([1,0])])
def test_context_transport_rejects_bad_geometry(raw):
    with pytest.raises(ValueError):tangent_transport(torch.tensor([1.,0.]),raw,ContextTransport('residual',1.))


def test_geometry_missing_zero_and_identical_not_conflated():
    a=torch.tensor([1.,0.]);b=torch.tensor([0.,1.]);z=torch.zeros(2)
    assert not compare_vectors(a,None)['available'] and not compare_vectors(a,torch.zeros(3))['available']
    assert compare_vectors(a,a.clone())['identical'] and compare_vectors(a,a)['cosine']==pytest.approx(1.)
    assert compare_vectors(a,b)['normalized_l2']==pytest.approx(math.sqrt(2))
    assert compare_vectors(a,z)['cosine'] is None


def test_scope_requires_native_read_only_and_default_has_no_effect(tiny):
    c=configure(tiny,False);before=sha(c);n=torch.ones(64);poles=[n]
    assert transport_poles(c,n,poles,'native',False) is poles
    assert transport_mesh(c,n,True,True) is n
    with pytest.raises(RuntimeError,match='read-only'):
        with context_transport_trial(c,ContextTransport('residual',1.)):begin_query(c,n,'native')
    assert sha(c)==before
    with c.evaluation_context(strict_content=True),context_transport_trial(c,ContextTransport('residual',1.)) as s:
        begin_query(c,n,'native');p=transport_poles(c,n,[n,n],'native',False);finish_query(c,n,p)
        assert s['queries'][0]['transport_status']=='unsupported_multi_pole_or_mode'
        with pytest.raises(ValueError):
            with context_transport_trial(c,ContextTransport()):pass
    assert sha(c)==before


def test_real_phase7_fork_and_same_pretarget_swap_control():
    from tools.probes.cam_native_phase7 import run_phase7
    r=run_phase7(17,modes=('native','residual1','late1'),swap_modes=('native','residual1'),repetitions=1)
    f=r['frontier'];assert r['initial_restored'] and f['anchor_restored'] and not f['release_permitted']
    for key,a in f['free_arms'].items():
        assert len(a['geometry'])==6 and a['paired_free']['pair_count']==6
        for x in a['geometry']:
            assert x['query']['raw']['available'] and x['onset']['token_input']['available']
            assert x['onset']['source_spike_frames']['available'] and x['onset']['raw_mesh_frames']['available']
    for key,rows in f['same_state_query_swaps'].items():
        assert len(rows)==6
        for row in rows:
            assert row['reference_prefix_advanced_without_motor_commit']
            for b in row['base_states'].values():
                assert b['exact_same_pretarget_state'] and b['restored']
                if b['same_query']:assert b['own']['raw_logits_sha256']==b['cross']['raw_logits_sha256']
    assert f['free_arms']['late1']['paired_free']['onset_identical_query_pairs']==f['free_arms']['native']['paired_free']['onset_identical_query_pairs']
