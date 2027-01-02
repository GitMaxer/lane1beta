"""Experimental single-owner ABI; no change to production random calls.

Only the exact PYR background Bernoulli and somatic OU callsites are replaced.
The live rates, OU retention, chemical sensitivity, refractory and native
comparator remain authoritative. One scoped draw of each kind per actual
clock/zone. Unrelated calls are forwarded. No synaptic-release intervention.
Run in an exclusive research process, never concurrently with other owners.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import inspect
import threading
import numpy as np
import torch
from ziwago.cortex.column import CorticalColumn
from ziwago.core import neuron as neuron_module
from random_field import Field, Stream, quantile_table

LOCK=threading.Lock()
MODES=("observe","portable_bg","portable_both")


def sha(x):
    a=x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()


@contextmanager
def scoped(owner, field: Field, mode):
    if mode not in MODES or type(field) is not Field:
        raise ValueError("unsupported physical random mode")
    old_bg,old_ou=torch.bernoulli,neuron_module.randn_like
    records={}
    tables={}
    columns={id(c):i for i,c in enumerate(owner.moe_cortex.columns)}
    pools={id(c.pyr):i for i,c in enumerate(owner.moe_cortex.columns)}
    cc=inspect.unwrap(CorticalColumn.step).__code__
    nc=inspect.unwrap(neuron_module.USNeuronPool.step).__code__

    def at(z,kind):
        clock=int(owner.moe_cortex.global_clock_tick)
        row=records.setdefault((clock,z),{})
        if kind in row: raise RuntimeError("duplicate exact native random address")
        return clock,row

    def bg(p,*args,**kwargs):
        frame=inspect.currentframe().f_back
        zone=columns.get(id(frame.f_locals.get("self")))
        if frame.f_code is not cc or zone is None or frame.f_locals.get("bg_rate_per_tick") is not p:
            return old_bg(p,*args,**kwargs)
        clock,row=at(zone,"background_mask")
        if mode=="observe":
            v=old_bg(p,*args,**kwargs); u_sha=None
        else:
            if p.dtype!=torch.float32:raise RuntimeError("unsupported background dtype")
            if p.device.type=="cpu":
                u=torch.from_numpy(field.uniform(tuple(p.shape),Stream.BACKGROUND,zone,clock))
            else:
                u=field.uniform(tuple(p.shape),Stream.BACKGROUND,zone,clock,device=p.device)
            v=(u<p).to(p.dtype);u_sha=sha(u)
        row.update(background_mask=sha(v),background_count=int(v.count_nonzero().item()),
                   background_rate=sha(p),background_rate_sum=float(p.double().sum().item()),
                   background_uniform=u_sha,background_n=p.numel())
        return v

    def ou(ref,pool):
        frame=inspect.currentframe().f_back
        zone=pools.get(id(pool))
        if frame.f_code is not nc or zone is None or frame.f_locals.get("self") is not pool:
            return old_ou(ref,pool)
        clock,row=at(zone,"ou_innovation")
        if mode!="portable_both":
            v=old_ou(ref,pool)
        else:
            if ref.dtype!=torch.float32:raise RuntimeError("unsupported OU dtype")
            if ref.device.type=="cpu":
                v=torch.from_numpy(field.normal(tuple(ref.shape),Stream.SOMATIC_OU,zone,clock))
            else:
                if ref.device not in tables:
                    tables[ref.device]=torch.from_numpy(quantile_table().copy()).to(ref.device)
                v=field.normal(tuple(ref.shape),Stream.SOMATIC_OU,zone,clock,
                               device=ref.device,table=tables[ref.device])
        row.update(ou_innovation=sha(v),ou_sum=float(v.double().sum().item()),
                   ou_square_sum=float(v.double().square().sum().item()),ou_n=v.numel())
        return v

    if not LOCK.acquire(blocking=False):
        raise RuntimeError("only one AGN6 native random scope allowed")
    try:
        torch.bernoulli=bg
        neuron_module.randn_like=ou
        yield records
    finally:
        torch.bernoulli=old_bg
        neuron_module.randn_like=old_ou
        LOCK.release()
