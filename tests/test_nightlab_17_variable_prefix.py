"""Independent native paired length diagnostic and EOS shortcut controls."""
from dataclasses import replace
import random
import numpy as np
import pytest
import torch

from tools.probes.nightlab_round17_variable_prefix import (
    cases,role_code,make_owner,capture,compare_same_prefix,score_summary,VOCAB,EOS,WORDS,LENGTHS)
from ziwago.organism.trainer_handoff import data_sha256


@pytest.fixture(autouse=True)
def restore_rng():
    py=random.getstate();np_rng=np.random.get_state();t=torch.random.get_rng_state()
    yield
    random.setstate(py);np.random.set_state(np_rng);torch.random.set_rng_state(t)


def test_variable_family_split_paired_mode_no_role_label_leakage():
    rows=cases();assert len(rows)==32
    train=[r for r in rows if r.split=='train'];dev=[r for r in rows if r.split=='dev']
    assert {r.family for r in train}.isdisjoint({r.family for r in dev})
    def unordered(c):return frozenset((c.prompt.split()[1],c.prompt.split()[4]))
    assert {unordered(r) for r in train}.isdisjoint({unordered(r) for r in dev})
    for rs in (train,dev):
        for family,role in {(c.family,c.role) for c in rs}:
            short,long=[next(c for c in rs if c.family==family and c.role==role and c.length==l) for l in LENGTHS]
            assert short.prompt.split()[:-1]==long.prompt.split()[:-1]
            assert len(short.response.split())==1 and len(long.response.split())==2
            assert short.response==long.response.split()[0]
            assert torch.equal(role_code(short.prompt),role_code(long.prompt))
        assert sum(c.length=='short' for c in rs)==sum(c.length=='long' for c in rs)==8
        for role in ('agent','recipient'):
            long=[c.response.split() for c in rs if c.role==role and c.length=='long']
            assert len({r[0] for r in long})==4
            assert len({r[1] for r in long})==4


def test_actual_native_same_prefix_eos_vs_continuation_and_rollback():
    core=make_owner(37);anchor=data_sha256(core.export_runtime_state())
    short,long=cases()[:2]
    a,_,_=capture(core,short,True);b,_,_=capture(core,long,True)
    assert len(a)==2 and len(b)==3
    assert a[1]['prefix']==b[1]['prefix']==(WORDS[short.response],)
    comparison=compare_same_prefix({'target':EOS,'position':1,'row':a[1]},
        {'target':WORDS[long.response.split()[1]],'position':1,'row':b[1]})
    assert comparison['eventful_both']
    w=core.spiking_language_loop.w_projector.detach().double()
    color=WORDS[long.response.split()[1]]
    margin=min(float(a[1]['read'].double()@(w[:,EOS]-w[:,color])),
               float(b[1]['read'].double()@(w[:,color]-w[:,EOS])))
    assert margin<=comparison['ceiling']+1e-8
    assert data_sha256(core.export_runtime_state())==anchor


def test_actual_free_prefix_replay_uses_only_committed_tokens():
    core=make_owner(37);anchor=data_sha256(core.export_runtime_state())
    c=next(c for c in cases() if c.split=='dev')
    free,out,_=capture(core,c,False,free=True)
    surface=out['surface_ids'][:2]
    assert surface and EOS not in surface
    exact=' '.join(core.decode_token(t).strip() for t in surface)
    assert core.encode_text(exact)==surface
    replay,_,_=capture(core,replace(c,response=exact),False)
    matched=[(a,b) for a,b in zip(free,replay) if a['prefix']==b['prefix']]
    assert matched and matched[0][0]['position']==0
    assert torch.equal(matched[0][0]['feature'],matched[0][1]['feature'])
    assert torch.equal(matched[0][0]['logits'],matched[0][1]['logits'])
    assert data_sha256(core.export_runtime_state())==anchor


def test_position_one_stop_and_continue_are_separate_native_rank_denominators():
    scores=torch.zeros(4,VOCAB);scores[:,EOS]=1
    y=torch.tensor([1,EOS,5,EOS]);pos=torch.tensor([0,1,1,2])
    stats=score_summary(scores,y,pos,torch.ones(4,dtype=torch.bool))
    assert stats['position1_stop']['top1']==1
    assert stats['position1_continue']['top1']==0
    assert stats['position1_continue']['eos_selected']==1
    assert stats['position1_stop']['total']==stats['position1_continue']['total']==1


def test_retained_prior_artifact_identity_and_consistency():
    from tools.probes.nightlab_round17_prior_evidence_check import run
    r=run()
    assert len(r['verified_file_sha256'])==5
    assert r['r16_ordinary_exact'] and r['r16_mixed_baseline_refused_candidate']
    assert all(v['aligned_full_dev_upper']<.1 for v in r['r13_r15'].values())
