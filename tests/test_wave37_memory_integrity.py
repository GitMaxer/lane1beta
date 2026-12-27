"""DHT owner/address evidence and optional memory guard regressions."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.memory.hippocampus import Hippocampus, SBCVSAShardedHippocampus
from ziwago.memory.nsm import NarrativeSelfModule
from ziwago.memory.phase_vsa import ThetaGammaStoryBinder
from ziwago.memory.tcc import ToroidalRelationAttractor
from ziwago.organism.trainer_handoff import data_sha256


def _sha(x):
    return data_sha256(export_runtime_tree(x))


def _owner_fixture():
    cfg=HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64)
    d=DualHippocampus(cfg,input_dim=32,seed=5)
    q=torch.arange(64,dtype=torch.float);ec=torch.ones(1,32);dg=torch.zeros(1,96)
    d.store_episode(ec,dg,q[None],.1,.1,language_payload={'query':q,'target_ids':[17],'key':'first'})
    d.store_episode(-ec,dg+1,-q[None],.2,.1)
    return d,q,ec,dg


def _rec(q,eid):
    return SimpleNamespace(recalled_episode_ids=[eid],recall_scores=[1.],predicted_next=q)


def test_single_live_but_incorrect_dht_owner_cannot_supply_token_vote():
    d,q,_,_=_owner_fixture();h=d.episodic
    assert set(d.language_evidence(_rec(q,0),q,[])[0])=={17}
    assert h.vsa_dht.episode_slot_codes[0][:3]!=h.vsa_dht.episode_slot_codes[1][:3]
    h.episodes[0][5]['dht_episode_id']=1;before=_sha(d)
    votes,_,diag=d.language_evidence(_rec(q,1),q,[],return_diagnostics=True)
    assert votes=={} and _sha(d)==before
    assert diag['episode_comparisons'][0]['status']=='inconsistent_dht_owner_address'


def test_owner_match_can_verify_legacy_bound_only_but_not_conflicting_source_receipt():
    d,q,_,_=_owner_fixture();h=d.episodic;dht=h.vsa_dht
    del dht.episode_slot_codes[0]
    assert set(d.language_evidence(_rec(q,0),q,[])[0])=={17}
    dht.episode_slot_codes[0]=dht.episode_slot_codes[1]
    assert not d.language_evidence(_rec(q,0),q,[])[0]


def test_owner_temporal_receipt_is_checked_when_present_without_using_current_context():
    d,q,ec,dg=_owner_fixture();h=d.episodic
    context=torch.arange(32,dtype=torch.float)
    d.store_episode(ec,dg,q[None],.1,.1,context=context,language_payload={'query':q,'target_ids':[18],'key':'ctx'})
    eid=h.episodes[-1][5]['dht_episode_id'];h._context_ema.fill_(-10.)
    assert set(d.language_evidence(_rec(q,eid),q,[])[0])=={18}
    h.episodes[-1][5]['query_context'].mul_(-1)
    assert not d.language_evidence(_rec(q,eid),q,[])[0]


def test_malformed_owner_quantizer_does_not_suppress_independent_valid_owner():
    d,q,ec,dg=_owner_fixture();h=d.episodic
    d.store_episode(ec,dg,q[None],.1,.1,language_payload={'query':q,'target_ids':[18],'key':'valid'})
    eid=h.episodes[-1][5]['dht_episode_id'];h.episodes[0][0].fill_(float('nan'))
    rec=SimpleNamespace(recalled_episode_ids=[0,eid],recall_scores=[1.,1.],predicted_next=q)
    votes,_,diag=d.language_evidence(rec,q,[],return_diagnostics=True)
    assert set(votes)=={18}
    assert diag['episode_comparisons'][0]['status']=='inconsistent_dht_owner_address'


def test_batched_address_quantizer_exact_scalar_codes_and_no_state_mutation():
    dht=SBCVSAShardedHippocampus();g=torch.Generator().manual_seed(7)
    requests=[]
    for dtype in (torch.float32,torch.float16,torch.bfloat16,torch.float64):
        for width in (0,1,16,32,96):
            v=torch.randn(2,width,generator=g).to(dtype)
            requests.extend((v,s) for s in range(4))
    before=_sha(dht)
    assert dht.vector_to_block_codes(requests)==[dht.vector_to_block_code(v,s) for v,s in requests]
    assert _sha(dht)==before


def test_negative_cue_gain_is_inhibitory_but_rms_share_is_nonnegative_bounded():
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),seed=5)
    cue=torch.arange(64,dtype=torch.float);cue=(cue>=cue.mean()).float()*2-1
    h.ca3_store(cue);h.ca3_retrieve(cue[None],cue_gain=-.1)
    assert h.last_ca3_metrics['cue_bias_rms']==pytest.approx(.1)
    assert 0.<=h.last_ca3_metrics['attractor_share']<=1.
    h.w_ca3_seq[0,0]=float('nan');before=_sha(h)
    with pytest.raises(ValueError,match='Nonfinite'):h.ca3_predict_next(torch.ones(64))
    assert _sha(h)==before


@pytest.mark.parametrize('bad',[torch.full((16,),float('nan')),torch.full((1,16),float('inf'))])
def test_experimental_phase_vsa_nonfinite_input_cannot_poison_weights_or_clocks(bad):
    b=ThetaGammaStoryBinder(16,7,seed=3);before=_sha(b)
    with pytest.raises(ValueError):b.learn_role(bad,1)
    with pytest.raises(ValueError):b.step(bad,learn=True)
    assert _sha(b)==before


def test_phase_vsa_invalid_modulators_and_hint_not_admitted_before_owner_mutation():
    b=ThetaGammaStoryBinder(16,7,seed=3);before=_sha(b);x=torch.ones(1,16)
    with pytest.raises(ValueError):b.step(x,ach=float('nan'))
    with pytest.raises(ValueError):b.step(x,role_hint=torch.full((7,),float('nan')))
    with pytest.raises(ValueError):b.learn_role(x,1,f_mod=float('nan'))
    assert _sha(b)==before


def test_optional_nsm_prior_finite_bound_for_extreme_gain_or_rejects_nonfinite():
    n=NarrativeSelfModule(16);before=_sha(n)
    with pytest.raises(ValueError):n.additive_prior(2,float('nan'))
    with pytest.raises(ValueError):n.self_vector(float('nan'))
    assert torch.equal(n.additive_prior(2,1e300),torch.zeros(16))
    assert _sha(n)==before


def test_tcc_nonfinite_angle_or_external_drive_fails_before_activity_mutation():
    t=ToroidalRelationAttractor(grid_size=4,d_vec=4,enabled=True);before=_sha(t)
    with pytest.raises(ValueError):t.place_bump(float('nan'),0.)
    with pytest.raises(ValueError):t.step(torch.full((4,4),float('nan')))
    assert _sha(t)==before


def test_tcc_exact_alias_tie_reports_ambiguity_independent_of_insertion_order():
    a=ToroidalRelationAttractor(grid_size=4,d_vec=4,enabled=True);b=deepcopy(a)
    vec=torch.ones(4)
    for t,labels in ((a,['first','second']),(b,['second','first'])):
        for label in labels:t.store_relation(label,vec)
        t.place_bump(*t.anchors['first'])
    assert _sha(a)==_sha(b)
    ra,rb=a.decode(),b.decode()
    assert ra==rb and ra['decoded'] is None and ra['ambiguous_labels']==['first','second']
