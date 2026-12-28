import math
import random
import pytest
from tools.probes.zano_research.elapsed_reward_reference import ExposureFrame,propose

PIN="1"*64

def review(frames,**kw):
    d=dict(source_receipt_sha256=PIN,n_zones=4,reward_tick=1000,reward_time_ms=40.,
           rpe=.5,priority_before=3.98925)
    d.update(kw)
    return propose(frames,**d)

def historical(frames,reward_time,rpe,priority):
    # Independent old source's zone-first insertion and age+offset formula.
    zones={}
    for offset,frame in enumerate(frames):
        for cid,gain in frame.zone_gains:
            z=zones.setdefault(cid,{"gains":{}})
            z["gains"][offset]=gain
    size=len(frames);age=reward_time-frames[-1].time_ms;gains={}
    for z in zones.values():
        for offset,g in z["gains"].items():
            gains[offset]=gains.get(offset,0.)+g
    weighted=0.
    for offset,gain in gains.items():
        elapsed=age+(size-1-offset)
        if elapsed<=512:
            ratio=elapsed/64.
            weighted+=min(1.,gain)*ratio*math.exp(1.-ratio)
    effective=float(rpe)*weighted/size
    return effective,priority*(1.+.5*effective)

def test_exact_old_1ms_arithmetic_with_sparse_zone_order():
    rng=random.Random(826)
    for n in (1,3,7,31):
        for j in range(50):
            frames=[]
            for i in range(n):
                ids=list(range(4));rng.shuffle(ids)
                gains=tuple((cid,rng.random()) for cid in ids[:rng.randrange(5)])
                if i==n-1 and not gains:gains=((0,.5),)
                frames.append(ExposureFrame(10+i,100.+i,gains))
            frames=tuple(frames);rt=frames[-1].time_ms+rng.randrange(1,513)
            rpe=(-1.,0.,.5,1.)[j%4]
            a=review(frames,reward_time_ms=rt,rpe=rpe)
            assert (a.effective_rpe,a.priority_after)==historical(frames,rt,rpe,3.98925)
            assert a.execution_permitted is False

def test_observed_nonuniform_time_not_guessed_index_and_signs():
    frames=(ExposureFrame(1,0.,((2,.3),(0,.9))),
            ExposureFrame(2,7.,()),
            ExposureFrame(3,10.,((0,.4),)))
    a=review(frames,reward_time_ms=40.,rpe=.5)
    k=lambda age:(age/64.)*math.exp(1.-age/64.)
    assert a.elapsed_frame_ms==(40.,33.,30.)
    assert a.effective_rpe==pytest.approx(.5*(k(40.)+.4*k(30.))/3.,abs=1e-16)
    assert a.effective_rpe!=historical(frames,40.,.5,3.98925)[0]
    b=review(frames,reward_time_ms=40.,rpe=-.5)
    z=review(frames,reward_time_ms=40.,rpe=0.)
    assert b.effective_rpe==-a.effective_rpe and b.priority_after<b.priority_before<a.priority_after
    assert z.effective_rpe==0 and z.priority_after==z.priority_before
    assert a.eligible_frames==2 and frames[0].zone_gains==((2,.3),(0,.9))

def test_boundary_expired_frame_not_reconstructed():
    f=(ExposureFrame(10,0.,((0,.9),)),ExposureFrame(11,10.,((1,.4),)))
    a=review(f,reward_time_ms=522.)
    assert a.expired_positive_frames==1 and a.eligible_frames==1
    assert a.elapsed_frame_ms==(522.,512.)
    assert a.effective_rpe==pytest.approx(.5*.4*(8.*math.exp(-7.))/2.)
    with pytest.raises(ValueError):review(f,reward_time_ms=522.1)
    with pytest.raises(ValueError):review((f[0],ExposureFrame(11,10.,())),reward_time_ms=522.)

@pytest.mark.parametrize("kind",["empty","gap","duplicate","same_time","time_reverse","missing_time","missing_zone","duplicate_zone","bad_gain","bad_zone","missing_pin","stale_reward","same_reward_time","negative_time","no_gain","bad_rpe","overflow"])
def test_malformed_refusal(kind):
    f=(ExposureFrame(1,1.,((0,.5),)),ExposureFrame(2,2.,((1,.5),)))
    kw={}
    if kind=="empty":f=()
    elif kind=="gap":f=(f[0],ExposureFrame(3,2.,((1,.5),)))
    elif kind=="duplicate":f=(f[0],ExposureFrame(1,2.,((1,.5),)))
    elif kind=="same_time":f=(f[0],ExposureFrame(2,1.,((1,.5),)))
    elif kind=="time_reverse":f=(f[0],ExposureFrame(2,.5,((1,.5),)))
    elif kind=="missing_time":f=(ExposureFrame(1,None,((0,.5),)),)
    elif kind=="missing_zone":f=(ExposureFrame(1,1.,None),)
    elif kind=="duplicate_zone":f=(ExposureFrame(1,1.,((0,.5),(0,.2))),)
    elif kind=="bad_gain":f=(ExposureFrame(1,1.,((0,float("nan")),)),)
    elif kind=="bad_zone":f=(ExposureFrame(1,1.,((4,.5),)),)
    elif kind=="missing_pin":kw["source_receipt_sha256"]=""
    elif kind=="stale_reward":kw["reward_tick"]=2
    elif kind=="same_reward_time":kw["reward_time_ms"]=2.
    elif kind=="negative_time":f=(ExposureFrame(1,-1.,((0,.5),)),)
    elif kind=="no_gain":f=(ExposureFrame(1,1.,()),)
    elif kind=="bad_rpe":kw["rpe"]=1.1
    elif kind=="overflow":kw["priority_before"]=float.fromhex("0x1.fffffffffffffp1023")
    with pytest.raises(ValueError):review(f,**kw)

def test_explicit_bounds_and_unrepresentable_time():
    with pytest.raises(ValueError):
        review(tuple(ExposureFrame(i+1,float(i),()) for i in range(1025)))
    with pytest.raises(ValueError):
        review((ExposureFrame(1,1.,((0,.5),)),),reward_time_ms=(1<<53)+1)
    with pytest.raises(ValueError):
        review((ExposureFrame(1,1.,((0,.5),)),),priority_before=(1<<53)+1)
