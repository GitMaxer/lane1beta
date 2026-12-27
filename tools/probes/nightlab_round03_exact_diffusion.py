"""Offline exact finite-domain reaction-diffusion control, never imported by runtime.

This is a comparator for the present Lane1 source blur, not a proposed
biological anatomy or default physics change. Index-distance units only.
"""
from __future__ import annotations
import json
import math
import torch


def _vector(value, name):
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
            or value.ndim!=1 or not 1<=value.numel()<=512
            or not value.is_floating_point()):
        raise ValueError(f'{name} must be a nonempty floating vector of <=512 cells')
    value=value.detach().to(device='cpu',dtype=torch.float64,copy=True)
    if not bool(torch.isfinite(value).all()) or bool((value<0).any()):
        raise ValueError(f'{name} must be finite and nonnegative')
    return value


def exact_reaction_diffusion(concentration, source, *, diffusion, tau_ms, dt_ms,
                             boundary='reflect'):
    """Closed linear held-source solution and actual integrated loss budget.

    Unit spacing. Reflecting wall has zero outward face flux. Absorbing
    ghost at zero concentration loses outward flux at each endpoint.
    Augment exp(A*dt) with source, decay, boundary and input-mass integrals.
    Dense O(N^3) reference; bounded to 512, not production-scale solver.
    """
    c,q=_vector(concentration,'concentration'),_vector(source,'source')
    d,tau,dt=map(float,(diffusion,tau_ms,dt_ms))
    if c.shape!=q.shape or boundary not in ('reflect','absorbing'):
        raise ValueError('invalid source shape or boundary')
    if not all(map(math.isfinite,(d,tau,dt))) or d<0 or tau<=0 or dt<0:
        raise ValueError('invalid finite kinetics')
    n=c.numel();k=1./tau
    if not math.isfinite(k):raise ValueError('decay rate exceeds reference range')
    a=torch.zeros(n+4,n+4,dtype=torch.float64)
    # Symmetric pairwise face exchange. Column sum is zero for no-flux wall.
    for i in range(n-1):
        a[i,i]-=d;a[i+1,i+1]-=d
        a[i,i+1]+=d;a[i+1,i]+=d
    if boundary=='absorbing':
        a[0,0]-=d;a[n-1,n-1]-=d
        a[n+1,0]+=d;a[n+1,n-1]+=d
    for i in range(n):a[i,i]-=k
    a[:n,n+3]=q
    a[n,:n]=k  # integrated decay loss
    a[n+2,n+3]=q.sum()  # integrated held source mass
    initial=torch.cat((c,torch.zeros(3,dtype=torch.float64),torch.ones(1,dtype=torch.float64)))
    y=torch.matrix_exp(a*dt) @ initial
    if not bool(torch.isfinite(y).all()):raise ValueError('reference solution exceeds finite range')
    out=y[:n];old=float(c.sum());new=float(out.sum());decay,escape,emission=map(float,y[n:n+3])
    return out,dict(old_mass=old,new_mass=new,held_source=emission,decay_loss=decay,
                    boundary_loss=escape,closure_residual=old+emission-decay-escape-new,
                    minimum=float(out.min()))


def moments(c):
    x=torch.arange(c.numel(),dtype=c.dtype);mass=c.sum()
    if not bool(mass>0):raise ValueError('positive mass required')
    mean=(x*c).sum()/mass
    return dict(mass=float(mass),mean=float(mean),variance=float(((x-mean)**2*c).sum()/mass))


def run_native_comparison():
    from ziwago.chemistry.volume import VolumeTransmission
    from tools.probes.volume_source_ledger import no_budget
    rows=[]
    # Same actual native initial concentration for both arms. Only quiet
    # continuation is compared, not alternative source placement or anatomy.
    for pos in (64,1):
        v=VolumeTransmission(129,no_d=.33,radius=16)
        ca=torch.zeros(129,dtype=torch.float64);ca[pos]=1.;z=torch.zeros_like(ca)
        v.step(ca,z,1.);initial=v.no.clone();mom0=moments(initial)
        for dt in (10.,50.,100.):
            v.no=initial.clone();native=v.step(z,z,dt).clone()
            corrected=no_budget(initial,z,native,v.kernel,dt_ms=dt,tau_ms=v.tau_no)
            row=dict(position=pos,dt_ms=dt,initial=mom0,native=moments(native),native_mass_residual=corrected['closure_residual'])
            for boundary in ('reflect','absorbing'):
                c,ledger=exact_reaction_diffusion(initial,z,diffusion=v.d_no,tau_ms=v.tau_no,dt_ms=dt,boundary=boundary)
                row[boundary]={'moments':moments(c),'ledger':ledger}
            rows.append(row)
    return rows

if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run_native_comparison(),sort_keys=True,indent=2))
