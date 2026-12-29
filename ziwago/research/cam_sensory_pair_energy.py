"""Experimental raw two-view same-source vs distinct-source energies.

For additive isotropic independent noise, midpoint and half-difference
have equal covariance and are independent. The ratio is diagnostic only;
correlation, gain shifts and source variation break that model.
"""
from __future__ import annotations
import math
import torch

ENERGY_MODES=("pair_energy_observe","pair_energy_admit")
ENERGY_KINDS=("cosine","single_first","single_second","joint_radius","joint_noise")


class PairEnergyIndex:
    def __init__(self,index):
        self.ids=index.ids
        if self.ids:
            self.a=torch.stack([r[3].detach().double() for r in index.refs])
            ds=(self.a[:,None,:]-self.a[None,:,:]).square().sum(dim=-1)
            ds.fill_diagonal_(math.inf)
            self.local=ds.min(dim=1).values.tolist()
        else:self.a=None;self.local=[]

    def observe(self,q1,q2,pair):
        if self.a is None or len(self.ids)<2 or {eid for eid,_ in pair["first"]["ranks"]}!=set(self.ids) or {eid for eid,_ in pair["second"]["ranks"]}!=set(self.ids):
            return None
        a=q1.detach().double().flatten();b=q2.detach().double().flatten()
        da=(self.a-a).square().sum(dim=1).tolist();db=(self.a-b).square().sum(dim=1).tolist()
        mean=(a+b)*.5;delta=(a-b)*.5
        dm=(self.a-mean).square().sum(dim=1).tolist();noise=float(delta.square().sum())
        return energy_metrics(self.ids,da,db,dm,self.local,noise)


def energy_metrics(ids,d1,d2,mid,local,noise):
    if (len(ids)<2 or any(len(x)!=len(ids) for x in (d1,d2,mid,local)) or len(set(ids))!=len(ids)
        or not math.isfinite(noise) or noise<0 or any(not math.isfinite(v) or v<0 for vs in (d1,d2,mid,local) for v in vs)):
        raise ValueError("Invalid actual pair Euclidean evidence")
    def ranks(v):return sorted(zip(ids,v,strict=True),key=lambda p:(p[1],p[0]))
    def single(r):
        eid,e=r[0];scale=local[ids.index(eid)];runner=r[1][1]
        valid=scale>1e-10 and e<runner and runner>0
        return dict(eid=eid,valid=valid,radius=e/scale if valid else None,ratio=e/runner if valid else None,scale=scale)
    a,b,p=ranks(d1),ranks(d2),ranks(mid)
    # Exact distinct-source minimum requires only the first two ranks
    # per view. If separate top IDs differ, their sum is optimal;
    # if they agree, swap one of the two to its next best source.
    if a[0][0]!=b[0][0]:
        diff=(math.fsum((a[0][1],b[0][1])),a[0][0],b[0][0])
    else:
        diff=min((math.fsum((a[0][1],b[1][1])),a[0][0],b[1][0]),
                 (math.fsum((a[1][1],b[0][1])),a[1][0],b[0][0]))
    eid,e=p[0];idx=ids.index(eid);scale=local[idx];runner=p[1][1]
    same=math.fsum((d1[idx],d2[idx]))
    valid=scale>1e-10 and e<runner and runner>0
    eps=1e-12*max(1.,scale)
    noise_valid=valid and (noise>eps or e<=eps)
    nr=(e/noise if noise>eps else 0.) if noise_valid else None
    joint=dict(eid=eid,valid=valid,scale=scale,radius=e/scale if valid else None,
        ratio=e/runner if valid else None,conflict=(diff[0]-same)/scale if valid else None,
        view_cap=max(d1[idx],d2[idx])/scale if valid else None,noise_valid=noise_valid,noise_ratio=nr,
        same_energy=same,distinct_energy=diff[0],distinct_ids=[diff[1],diff[2]],midpoint_residual=e,half_difference_energy=noise)
    return dict(first_ranks=a,second_ranks=b,midpoint_ranks=p,first=single(a),second=single(b),joint=joint)


def choose_energy(pair,policy):
    if pair is None:return None
    if policy.energy_kind=="cosine":
        from .cam_sensory_pair import choose_pair
        return choose_pair(pair,policy)
    e=pair.get("energy")
    if e is None:return None
    k=policy.energy_kind
    r=e["first" if k=="single_first" else "second"] if k in ("single_first","single_second") else e["joint"]
    if not r["valid"] or r["radius"]>policy.energy_radius or r["ratio"]>policy.energy_ratio:return None
    if k in ("joint_radius","joint_noise"):
        if r["conflict"]<policy.energy_conflict or r["view_cap"]>policy.energy_view_cap:return None
        if k=="joint_noise" and (not r["noise_valid"] or r["noise_ratio"]>policy.energy_noise_limit):return None
    return r["eid"]
