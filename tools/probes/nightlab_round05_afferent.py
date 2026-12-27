"""Exact prior source versus candidate: opt-in native recovery and arithmetic."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch

from ziwago.cortex import afferent_delivery as delivery
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def load_source(path):
    spec=importlib.util.spec_from_file_location("nightlab_prior_afferent",path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def arr(t):
    return [v if math.isfinite(v) else str(v) for v in t.double().flatten().tolist()]


def extreme(old):
    rows=[]
    for mode,dtype,vals,down in [
        ("compete",torch.float16,[.0001,.0002,0],[1,1,1]),
        ("compete",torch.float32,[1e-23,2e-23,0],[1,1,1]),
        ("compete",torch.float32,[1e20,2e20,0],[1,1,1]),
        ("available",torch.float32,[2e38,2e38,2e37,2e37],[1,1,0,0]),
        ("available",torch.float32,[2e38,2e38,2e37],[1,1,0]),
        ("available",torch.float64,[1e300,1e300,1e-100],[1,0,0]),
        ("compete",torch.float64,[1e300,1e100],[1,1]),
    ]:
        x=torch.tensor([vals],dtype=dtype)
        mask=torch.tensor([down],dtype=torch.bool)
        kwargs=dict(down=mask,refractory=torch.zeros_like(mask),
                    can_recover=torch.ones_like(mask),wake=torch.zeros_like(mask),
                    layers={"all":slice(0,x.shape[1])},mode=mode,cue_threshold=.2)
        r=dict(mode=mode,dtype=str(dtype),input=arr(x))
        for name,mod in [("prior",old),("candidate",delivery)]:
            try: r[name]=arr(mod.redistribute_ff(x,**kwargs))
            except ValueError as exc:r[name]={"rejected":str(exc)}
        rows.append(r)
    return rows


def decimal_oracle():
    """Independent 1500-digit reference for wide fallback, not a G3 test."""
    import decimal
    import random
    gen=random.Random(384)
    passed=rejected=0
    cases=[]
    for dtype,(lo,hi) in [(torch.float16,(-24,15)),(torch.bfloat16,(-133,127)),
                          (torch.float32,(-149,127)),(torch.float64,(-1074,1023))]:
        for quadratic in (False,True):
            for i in range(250):
                vals=[0. if gen.random()<.1 else math.ldexp(gen.uniform(.5,1.0),gen.randint(lo,hi))
                      for _ in range(6)]
                x=torch.tensor([vals],dtype=dtype)
                if not bool(x.isfinite().all()):continue
                donor=torch.tensor([[True,False,True,False,True,False]])
                if quadratic:donor.fill_(True)
                src=torch.where(donor,x,0)
                rec=src if quadratic else torch.where(~donor,x,0)
                with decimal.localcontext() as ctx:
                    ctx.prec=1500
                    xx=[decimal.Decimal.from_float(v) for v in x.double().flatten().tolist()]
                    ss=[decimal.Decimal.from_float(v) for v in src.double().flatten().tolist()]
                    ww=[decimal.Decimal.from_float(v)**(2 if quadratic else 1)
                        for v in rec.double().flatten().tolist()]
                    total=sum(ss);den=sum(ww)
                    z=[float(a-b+total*w/den) if den else float(a)
                       for a,b,w in zip(xx,ss,ww)]
                expected=torch.tensor([z],dtype=dtype)
                try:
                    out=delivery._wide_redistribution(x,src,rec,quadratic=quadratic)
                except ValueError:
                    assert not bool(expected.isfinite().all())
                    rejected+=1; continue
                assert bool(expected.isfinite().all())
                eps=torch.finfo(dtype).eps;tiny=torch.finfo(dtype).tiny
                assert torch.allclose(out,expected,rtol=4*eps,atol=tiny*eps*2)
                cases.append(dict(dtype=str(dtype),quadratic=quadratic,i=i,input=arr(x),
                                  expected=arr(expected),actual=arr(out)))
                passed+=1
    return dict(passed=passed,rejected=rejected,failures=0,
                case_sha256=data_sha256(cases),seed=384,decimal_precision=1500,
                tolerances="rtol=4*dtype_eps, atol=2*dtype_tiny*dtype_eps")


def native_pairs(old):
    # Test fixture import only here; same exact native owner per arm.
    from test_night02_mesh_recovery_exposure import native_fixture, route_windows
    rows=[]
    for mode in ("observe","available","compete","arbor","last-arbor","last-cohort"):
        for partial in (False,True):
            c=native_fixture()
            for col in c.moe_cortex.columns:
                p=col.pyr
                p.enable_elif_metabolic_gate=True
                p.down_phase_mask.fill_(True)
                if partial:p.down_phase_mask[:,::2]=False
                p.refr.zero_();p.energy.fill_(1);p.wake_cue_threshold=.25
                col.w_ff.w_slow.zero_();col.w_ff.w_fast.zero_()
                col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
                for i in range(col.zcfg.n_neurons):
                    col.w_ff.w_slow[i,:]=.0002*(i%4+1)
                col.w_rec.w_slow.zero_();col.w_rec.w_fast.zero_()
                col.w_fb.w_slow.zero_();col.w_fb.w_fast.zero_()
                col.dendrite.w_syn.zero_();col.dendrite.alpha.zero_()
            anchor=data_sha256(c.export_runtime_state())
            arms=[]
            for name,route in (("prior",old.route),("candidate",delivery.route)):
                with patch.object(delivery,"route",route), c.evaluation_context(), delivery.delivery_experiment(c,mode) as log:
                    out,windows,onsets,_=route_windows(c,([0,1],[1,2]))
                    arm=dict(name=name,anchor=anchor,mid=data_sha256(c.export_runtime_state()),
                        output=data_sha256(export_runtime_tree(out)),
                        windows=[data_sha256(export_runtime_tree(w)) for w in windows],
                        log_sha=data_sha256(log),ticks=c.chemistry.tick,onsets=onsets,
                        observed_columns=[r["column"] for r in log],moved=[r["moved"] for r in log])
                arm["restored"]=data_sha256(c.export_runtime_state())
                assert arm["restored"]==anchor
                arms.append(arm)
            assert all(arms[0][key]==arms[1][key] for key in arms[0] if key!="name")
            rows.append(dict(mode=mode,partial_down=partial,arms=arms))
    return rows


def timings(old):
    g=torch.Generator().manual_seed(52)
    rows=[]
    for batch in (1,8):
        x=.01+.09*torch.rand(batch,1024,generator=g)
        mask=torch.rand(batch,1024,generator=g)<.5
        for mode in ("available","compete","cohort"):
            args=dict(down=mask,refractory=torch.zeros_like(mask),
                      can_recover=torch.ones_like(mask),wake=torch.zeros_like(mask),
                      layers={"all":slice(0,x.shape[1])},mode=mode,cue_threshold=.2)
            a=old.redistribute_ff;b=delivery.redistribute_ff
            for _ in range(10):a(x,**args);b(x,**args)
            samples=[]
            for i in range(10):
                out={}
                for name,fn in ([("prior",a),("candidate",b)] if i%2==0 else [("candidate",b),("prior",a)]):
                    start=time.perf_counter()
                    for _ in range(100):fn(x,**args)
                    out[name]=(time.perf_counter()-start)*10  # ms/call
                samples.append(out)
            rows.append(dict(batch=batch,mode=mode,
                prior_ms=statistics.median(s["prior"] for s in samples),
                candidate_ms=statistics.median(s["candidate"] for s in samples),
                paired_ratio=statistics.median(s["candidate"]/s["prior"] for s in samples)))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--baseline-source",required=True)
    arg=p.parse_args();torch.set_num_threads(2);old=load_source(arg.baseline_source)
    print(json.dumps(dict(torch=torch.__version__,extremes=extreme(old),
                          native=native_pairs(old),decimal=decimal_oracle(),timing=timings(old)),
                     sort_keys=True,allow_nan=False,separators=(",",":")))
