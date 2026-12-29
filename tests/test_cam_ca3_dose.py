import copy
import pytest
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial
from ziwago.research.cam_ca3_dose import dose_writer_trial,offdiag_novelty


def test_exact_outer_product_similarity():
    width=8
    for x,y in [(0,255),(3,3),(3,7),(3,12),(1,15),(10,240)]:
        def v(code):
            return torch.tensor([1. if code&(1<<i) else -1. for i in range(width)]).double()
        a=torch.outer(v(x),v(x));a.fill_diagonal_(0.)
        b=torch.outer(v(y),v(y));b.fill_diagonal_(0.)
        assert offdiag_novelty(x,(y,),width)==pytest.approx(1-max(0,float((a*b).sum()/(a.norm()*b.norm()))))
    assert offdiag_novelty(3,(),8)==1
    assert offdiag_novelty(3,(252,),8)==0
    with pytest.raises(ValueError):offdiag_novelty(256,(),8)


def run(mode=None,yoked=()):
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=64,n_ca3=64,ca3_steps=6),seed=202)
    x=torch.randn(9,32,generator=torch.Generator().manual_seed(7))
    x=torch.cat((x,x[:1],x[:1],x[1:2]))
    schedule=tuple(data_sha256(v) for v in x)
    code=[]
    with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=runtime_source_sha256(),anchor_sha256=auto_owner_sha(h),disposable=True) as rows:
        def loop():
            for v in x:
                h.reset_ca3_sequence();h.step(v,ach=.8,adenosine=0.,learn=True)
        if mode is None:
            loop()
        else:
            with dose_writer_trial(h,mode=mode,start=9,stop=12,yoked=yoked,disposable=True) as code:
                loop()
    return h,rows,code


def test_zero_dose_no_decay_or_delta_but_real_tick():
    h,r,d=run("adaptive")
    assert h.n_stored==h.tick_n==12
    assert d[9]["dose"]==d[10]["dose"]==d[11]["dose"]==0.
    assert r[9]["pre_auto_sha256"]==r[9]["after_auto_sha256"]
    assert r[10]["pre_auto_sha256"]==r[10]["after_auto_sha256"]
    assert r[11]["pre_auto_sha256"]==r[11]["after_auto_sha256"]


def test_unit_yoked_exact_native():
    a,ar,_=run()
    b,br,d=run("yoked",(1.,1.,1.))
    assert auto_owner_sha(a)==auto_owner_sha(b)
    assert ar==br and all(x["dose"]==1 for x in d)


def test_separated_decay_and_write_controls():
    _,a,da=run("delta_only")
    _,b,db=run("decay_only")
    assert da[9]["delta_dose"]==0 and da[9]["actual_decay"]<1
    assert db[9]["delta_dose"]==1 and db[9]["actual_decay"]==1
    assert a[9]["pre_auto_sha256"]!=a[9]["after_auto_sha256"]
    assert b[9]["pre_auto_sha256"]!=b[9]["after_auto_sha256"]


def test_scope_rejects_live_and_malformed_schedule():
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=64,n_ca3=64),seed=1)
    for kwargs in (dict(mode="adaptive",start=0,stop=1,disposable=False),
                   dict(mode="yoked",start=0,stop=1,yoked=(float("nan"),),disposable=True)):
        with pytest.raises(ValueError):
            with dose_writer_trial(h,**kwargs):pass
