"""Family split/no-label alignment and real native CPU receipt contract."""
from dataclasses import replace
import random
import numpy as np
import pytest
import torch

from tools.probes.nightlab_round13_teacher_alignment import (
    cases, role_code, prompt_role, owner, capture, offline, fit_ridge, metrics,
    ENTITIES,ROLES,WORDS,EOS,VOCAB)
from ziwago.organism.trainer_handoff import data_sha256


@pytest.fixture(autouse=True)
def restore_rng():
    py=random.getstate();np_rng=np.random.get_state();t=torch.random.get_rng_state()
    yield
    random.setstate(py);np.random.set_state(np_rng);torch.random.set_rng_state(t)


def test_roles_and_families_independent_of_filler_identity():
    rows=cases()
    splits={s:[c for c in rows if c.split==s] for s in ('train','dev')}
    assert {c.family for c in splits['train']}.isdisjoint({c.family for c in splits['dev']})
    def unordered(c):return frozenset((c.prompt.split()[1],c.prompt.split()[3]))
    assert {unordered(c) for c in splits['train']}.isdisjoint({unordered(c) for c in splits['dev']})
    for s,cs in splits.items():
        assert {c.response for c in cs}==set(ENTITIES)
        for e in ENTITIES:
            assert sum(c.response==e and c.role=='agent' for c in cs)==sum(c.response==e and c.role=='recipient' for c in cs)==1
    for role in ROLES:
        selected=[c for c in rows if c.role==role]
        assert all(prompt_role(c.prompt)==role for c in selected)
        assert all(torch.equal(role_code(c.prompt),role_code(selected[0].prompt)) for c in selected)
    assert not torch.equal(role_code(rows[0].prompt),role_code(rows[1].prompt))
    with pytest.raises(ValueError):role_code('arbitrary unrecognized query')


def test_actual_native_onset_alignment_and_continuation_exact_rollback():
    core=owner(19);before=data_sha256(core.export_runtime_state())
    c=cases()[0]
    plain,_,plain_sha=capture(core,c,False)
    aligned,_,aligned_sha=capture(core,c,True)
    assert plain_sha==aligned_sha==before==data_sha256(core.export_runtime_state())
    assert len(plain)==len(aligned)==2
    assert plain[0]['prefix']==aligned[0]['prefix']==()
    assert plain[1]['prefix']==aligned[1]['prefix']==(WORDS[c.response],)
    assert plain[0]['role_trace'] is None and plain[1]['role_trace'] is None
    assert aligned[0]['role_trace'] is not None and aligned[1]['role_trace'] is None
    assert plain[0]['physical_sha']==aligned[0]['physical_sha']
    assert torch.equal(plain[0]['pre_role'],aligned[0]['pre_role'])
    assert not torch.equal(plain[0]['features'],aligned[0]['features'])
    assert plain[0]['eventful'] and aligned[0]['eventful']


def test_actual_native_free_prefix_replayed_only_for_matching_prefix():
    core=owner(19);before=data_sha256(core.export_runtime_state())
    c=next(c for c in cases() if c.split=='dev')
    free,outcome,_=capture(core,c,True,free=True)
    assert outcome['surface_ids'] and outcome['surface_ids'][0]!=EOS
    token=outcome['surface_ids'][0]
    ref=replace(c,response=core.decode_token(token).strip())
    assert core.encode_text(ref.response)==[token]
    replay,_,_=capture(core,ref,True)
    assert len(free)==len(replay)==2
    for a,b in zip(free,replay):
        assert a['prefix']==b['prefix']
        assert a['physical_sha']==b['physical_sha']
        assert torch.equal(a['features'],b['features'])
        assert torch.equal(a['logits'],b['logits'])
    assert data_sha256(core.export_runtime_state())==before


def test_external_readout_never_uses_heldout_targets_to_fit():
    gen=torch.Generator().manual_seed(7)
    rows=[]
    for i,c in enumerate(cases()):
        for p in (0,1):
            x=torch.rand(516,generator=gen)
            obs={'read':x,'logits':torch.zeros(VOCAB),'eventful':True}
            rows.append({'family':c.family,'split':c.split,'role':c.role,
                         'position':p,'target':WORDS[c.response] if p==0 else EOS,'plain':obs})
    first=offline(rows,'plain')
    changed=[dict(r,target=(r['target']+1)%VOCAB) if r['split']=='dev' else r for r in rows]
    second=offline(changed,'plain')
    assert first['weights_sha']==second['weights_sha']
    assert first['train']==second['train']
    assert first['dev']!=second['dev']


def test_rank_ties_and_eventless_never_count_as_correct():
    s=torch.zeros(3,VOCAB);t=torch.tensor([0,EOS,0])
    out=metrics(s,t,torch.tensor([0,1,0]),torch.tensor([True,True,False]))
    assert out['content']['total']==2 and out['content']['eventful']==1 and out['content']['top1']==1
    assert out['termination']['rank_mean']==VOCAB and out['termination']['top1']==0
