import numpy as np
from collections import Counter
from .native_operator_paired import PairedModel,PLANS,histogram_sham,reveal_score,hasharray,FrozenProvider
from ..blue_zone_activation.geometry import Frame,unit


def test_paired_model_qualifies_only_crossfit_advantage_and_frozen_choice():
    rng=np.random.default_rng(42);groups=np.repeat(np.arange(4),4)
    H=np.zeros((16,64));H[:,48]=1.;H[:,0]=np.tile([1,1,-1,-1],4);H[:,1:5]=.02*rng.normal(size=(16,4));H=unit(H)
    U=np.zeros((16,4));correct=np.zeros((16,4),bool);C=np.ones((16,4));j=np.where(H[:,0]>0,0,1)
    U[np.arange(16),j]=1.25;correct[np.arange(16),j]=True
    model,q=PairedModel.fit(H,U,correct,C,groups);assert q['qualified'] and model.qualification and q['alternatives']>=3
    f=Frame(H[2],'factorized');pin=model.pin;print(model.choose(f));assert model.choose(f)[0]==PLANS[1];assert model.pin==pin
    # An unobserved context must not gain access on source affinity alone.
    x=H[2].copy();x[48]=0;x[49]=1.;f2=Frame(unit(x),'factorized');assert model.choose(f2)[0]==PLANS[model.global_index]
    same=np.tile(np.array([1.25,0.,0.,0.]),(16,1));cc=same>0
    model,q=PairedModel.fit(H,same,cc,C,groups);assert not q['qualified'] and model.choose(f)[1]['reason']=='crossfit_gate_refusal'


def test_reveal_score_after_forward_and_matching_sham():
    scores=np.array([.1,.2,.4],dtype=np.float32);r={'score_hash':hasharray(scores),'winner':2,'observed_eventful':True,'logs':[]}
    q=reveal_score(scores,r,2);assert q['correct'] and q['competing_id']==1 and q['raw_margin']>0
    w=reveal_score(scores,r,1);assert not w['correct'] and w['competing_id']==2 and w['raw_margin']<0
    try:reveal_score(scores+1,r,1)
    except (AssertionError,ValueError,RuntimeError):pass
    else:raise AssertionError('mutated raw score accepted')
    a={'a':'original','b':'tensor','c':'tensor','d':'hybrid'};b,n=histogram_sham(a,123);assert n>0 and Counter(a.values())==Counter(b.values())
    assert histogram_sham({'a':'original','b':'original'},123)==(None,0)


def test_frozen_provider_never_accepts_teacher_update():
    p=FrozenProvider(type('S',(),{'nbytes':42})(),{})
    try:p.observe(0)
    except RuntimeError:pass
    else:raise AssertionError('held teacher accepted')
