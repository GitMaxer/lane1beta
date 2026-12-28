import itertools
import torch
from ziwago.research.temporal_completion_certificate import certify
from ziwago.research.native_count_latency_archive import native_count_latency,decode_latency

def features(s):
    n=len(s)//2;c0,l0=native_count_latency(s[:n]);c1,l1=native_count_latency(s[n:]);return torch.cat((c0,c1,decode_latency(l0,n),decode_latency(l1,len(s)-n),torch.ones(1)))

def test_exhaustive_future_binary_completions():
    g=torch.Generator().manual_seed(41);covered=0
    for _ in range(10):
        w=torch.randn(9,3,generator=g)
        for past in itertools.product((0.,1.),repeat=4):
            p=torch.tensor(past).reshape(2,2);r=certify(p,4,w)
            for future in itertools.product((0.,1.),repeat=4):
                z=features(torch.cat((p,torch.tensor(future).reshape(2,2))))@w
                if r["certified"]:
                    covered+=1;assert z.argmax()==r["winner"]
                    rival=z.clone();rival[r["winner"]]=-torch.inf
                    assert float(z[r["winner"]]-rival.max())>=r["minimum_margin"]-1e-6
    assert covered>0

def test_ties_refused_even_at_full():
    w=torch.ones(5,2);p=torch.ones(3,1)
    assert not certify(p,3,w)["certified"]

def test_refractory_bound_exhaustive_and_not_weaker():
    g=torch.Generator().manual_seed(73);w=torch.randn(5,3,generator=g)
    for length in (1,2,3,4):
        for past in itertools.product((0.,1.),repeat=length):
            if any(past[i] and past[j] for i in range(length) for j in range(i+1,min(length,i+3))):continue
            p=torch.tensor(past).reshape(-1,1);a=certify(p,5,w);b=certify(p,5,w,minimum_gap=3)
            assert b["minimum_margin"]>=a["minimum_margin"]-1e-10
            for future in itertools.product((0.,1.),repeat=5-length):
                v=past+future
                if any(v[i] and v[j] for i in range(5) for j in range(i+1,min(5,i+3))):continue
                z=features(torch.tensor(v).reshape(-1,1))@w
                if b["certified"]:
                    assert z.argmax()==b["winner"]
                    rival=z.clone();rival[b["winner"]]=-torch.inf
                    assert float(z[b["winner"]]-rival.max())>=b["minimum_margin"]-1e-6

def test_cached_refractory_bound_matches_scalar_candidate():
    from ziwago.research.temporal_completion_certificate import CachedCompletionCertificate
    g=torch.Generator().manual_seed(7);w=torch.randn(9,3,generator=g);c=CachedCompletionCertificate(w,8,3)
    for _ in range(10):
        s=torch.zeros(8,2)
        for t in range(8):
            for j in range(2):
                if not s[max(t-2,0):t,j].any():s[t,j]=torch.randint(2,(),generator=g)
        for t in range(1,9):
            a=certify(s[:t],8,w,minimum_gap=3);b=c(s[:t]);v=certify(s[:t],8,w,minimum_gap=3,vectorized=True)
            assert (a["winner"],a["certified"])==(v["winner"],v["certified"])
            assert abs(a["minimum_margin"]-v["minimum_margin"])<1e-6
            assert (a["winner"],a["certified"])==(b["winner"],b["certified"])
            assert abs(a["minimum_margin"]-b["minimum_margin"])<1e-6
    assert c.tensor_bytes()>w.numel()*w.element_size()

def test_unsupported_precision_subnormal_and_overflow_refused():
    import pytest
    p=torch.ones(2,1);w=torch.ones(5,2)
    old=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        with pytest.raises(ValueError):certify(p,3,w)
    finally:torch.set_float32_matmul_precision(old)
    for value in (1e-40,torch.finfo(torch.float32).max):
        with pytest.raises(ValueError):certify(p,3,torch.full_like(w,value))
