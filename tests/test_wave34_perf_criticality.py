"""Independent Wave33 scalar reference vs Wave34 bounded exact optimization."""
from collections import deque
import math
import pickle
import struct
import numpy as np
import pytest
import torch
from ziwago.core.criticality import CriticalityMonitor

class Reference(CriticalityMonitor):
    @staticmethod
    def _validated_activity_total(activity, name):
        if not isinstance(activity, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if activity.numel() == 0:
            return 0.0
        if not bool(torch.isfinite(activity).all()):
            raise ValueError(f"{name} must contain only finite values")
        if bool((activity < 0).any()):
            raise ValueError(f"{name} must contain non-negative spike counts")
        total = float(activity.detach().sum().item())
        if not math.isfinite(total) or total < 0.0:
            raise ValueError(f"{name} total must be finite and non-negative")
        return total

    def _mr_estimate(self, act_buf=None):
        buf = self.activity if act_buf is None else act_buf
        a = np.asarray(list(buf), dtype=float)
        a = a - a.mean()
        v = (a * a).mean() + 1e-12
        if v < 1e-9:
            return None
        rs, ks = [], []
        for k in range(1, min(self.k_max, len(a) - 1) + 1):
            r_k = float((a[:-k] * a[k:]).mean() / v)
            if r_k > 1e-6:
                rs.append(np.log(r_k)); ks.append(k)
        if len(ks) < 2:
            return None
        slope_ols = float(np.polyfit(ks, rs, 1)[0])
        pair_slopes = [(rs[j] - rs[i]) / max(1, ks[j] - ks[i])
                       for i in range(len(ks)) for j in range(i + 1, len(ks))]
        slope_med = float(np.median(pair_slopes)) if pair_slopes else slope_ols
        return float(np.clip(np.exp(.65*slope_ols + .35*slope_med), 0.0, 3.0))


def bits(x):
    return None if x is None else struct.pack('d', x)


@pytest.mark.parametrize('kmax', [2, 15, 16, 20, 64, 128, 129])
def test_exact_estimate(kmax):
    rng=np.random.default_rng(591)
    a,b=CriticalityMonitor(k_max=kmax),Reference(k_max=kmax)
    n=512
    for data in [np.ones(n), np.arange(n), rng.random(n), np.sin(np.arange(n)*.007)+2,
                 np.sin(np.arange(n)*.14)+2]+[np.cumsum(rng.random(n)-.5)+n for _ in range(10)]:
        h=deque(data.tolist())
        assert bits(a._mr_estimate(h)) == bits(b._mr_estimate(h))


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32,torch.float64, torch.long])
def test_activity_total_raw_and_invalid(dtype):
    vals=[torch.tensor([0,2,3], dtype=dtype), torch.zeros(0,dtype=dtype),
          torch.tensor([0,-1],dtype=dtype),torch.arange(64,dtype=dtype).reshape(8,8).T]
    if dtype.is_floating_point:
        vals += [torch.tensor([-0.,0.],dtype=dtype),torch.tensor([float('inf'),-1],dtype=dtype),
                 torch.tensor([float('-inf'), 2],dtype=dtype),torch.tensor([float('nan'),-1],dtype=dtype),
                 torch.tensor([torch.finfo(dtype).max]*2,dtype=dtype)]
    def outcome(fn, v):
        try: return bits(fn(v,'input'))
        except Exception as e: return type(e),str(e)
    for value in vals:
        assert outcome(CriticalityMonitor._validated_activity_total,value)==outcome(Reference._validated_activity_total,value)


def test_push_and_zones_state_exact():
    a,b=CriticalityMonitor(window_size=64),Reference(window_size=64)
    rng=np.random.default_rng(20)
    for tick in range(100):
        # Smooth counts exercise fully populated lag pairs; irregular counts
        # exercise partial lag support and scalar fallback.
        z=torch.tensor(np.sin(tick*.025)*.25+.5 > rng.random((16,1024)),dtype=torch.float32)
        curr=z.flatten(); prev=curr if tick==0 else prev
        for m in (a,b):
            m.push(curr,prev)
            m.push_zones({str(i):row for i,row in enumerate(z)})
            if tick==70: m.configure_window(48)
        assert pickle.dumps(a.__dict__)==pickle.dumps(b.__dict__)
        prev=curr
