"""Experimental three physical observations; no admission before last step."""
from __future__ import annotations
from contextlib import contextmanager
import math
import torch
from .cam_sensory_pair_energy import PairEnergyIndex,energy_metrics

TRIPLET_MODES=("triplet_observe","triplet_admit")
TRIPLET_KINDS=("pair_first_two","single_third","all_three","trimmed")

@contextmanager
def sensory_triplet_group(owner):
    from .cam_sensory_anchor import _SCOPE
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner or s["mode"]!="read" or s["policy"].mode not in TRIPLET_MODES or s.get("pair_group") is not None:
        raise RuntimeError("Explicit nonnested three-view group required")
    s["pair_group"]=dict(start_tick=int(owner.tick_n),count=0,limit=3,first=None,invalid=False,views=[])
    try:yield
    finally:s["pair_group"]=None

def multi_energy_metrics(ids,distances,centroid_residual,local,ssw):
    if (len(distances)!=3 or len(ids)<2 or len(set(ids))!=len(ids)
        or any(len(x)!=len(ids) for x in (*distances,centroid_residual,local)) or not math.isfinite(ssw) or ssw<0
        or any(not math.isfinite(v) or v<0 for x in (*distances,centroid_residual,local) for v in x)):
        raise ValueError("Invalid actual triplet evidence")
    ranks=[sorted(zip(ids,x,strict=True),key=lambda p:(p[1],p[0])) for x in distances]
    pooled=sorted(zip(ids,centroid_residual,strict=True),key=lambda p:(p[1],p[0]))
    eid,residual=pooled[0];idx=ids.index(eid);scale=local[idx];runner=pooled[1][1]
    same=math.fsum(x[idx] for x in distances)
    tops=[x[0][0] for x in ranks];base=math.fsum(x[0][1] for x in ranks)
    if len(set(tops))>1:distinct=base;different=tops
    else:
        alternatives=[]
        for j,r in enumerate(ranks):
            names=list(tops);names[j]=r[1][0]
            alternatives.append((math.fsum(x[1][1] if k==j else x[0][1] for k,x in enumerate(ranks)),names))
        distinct,different=min(alternatives,key=lambda z:(z[0],z[1]))
    valid=scale>1e-10 and residual<runner and runner>0
    eps=1e-12*max(1.,scale)
    nv=valid and (ssw>eps or residual<=eps)
    T=(6.*residual/ssw if ssw>eps else 0.) if nv else None
    singles=[]
    for r in ranks:
        i,v=r[0];l=local[ids.index(i)];v2=r[1][1];ok=l>1e-10 and v<v2 and v2>0
        singles.append(dict(eid=i,valid=ok,radius=v/l if ok else None,ratio=v/v2 if ok else None,scale=l))
    return dict(view_ranks=ranks,centroid_ranks=pooled,singles=singles,
        joint=dict(eid=eid,valid=valid,scale=scale,radius=residual/scale if valid else None,
            ratio=residual/runner if valid else None,conflict=(distinct-same)/scale if valid else None,
            view_cap=max(x[idx] for x in distances)/scale if valid else None,noise_valid=nv,noise_ratio=T,
            same_energy=same,distinct_energy=distinct,distinct_ids=different,centroid_residual=residual,within_energy=ssw))

class TripletIndex(PairEnergyIndex):
    def observe_triplet(self,views):
        if self.a is None or len(self.ids)<2 or any({eid for eid,_ in snap["ranks"]}!=set(self.ids) for snap,_ in views):return None
        q=[v.detach().double().flatten() for _,v in views]
        dist=[(self.a-v).square().sum(dim=1).tolist() for v in q]
        center=torch.stack(q).mean(dim=0)
        dr=(self.a-center).square().sum(dim=1).tolist()
        ssw=math.fsum(float((v-center).square().sum()) for v in q)
        all3=multi_energy_metrics(self.ids,dist,dr,self.local,ssw)
        pair_rows=[]
        for i,j,k in ((0,1,2),(0,2,1),(1,2,0)):
            mean=(q[i]+q[j])*.5;delta=(q[i]-q[j])*.5
            mid=(self.a-mean).square().sum(dim=1).tolist();noise=float(delta.square().sum())
            e=energy_metrics(self.ids,dist[i],dist[j],mid,self.local,noise)
            p=e["joint"];idx=self.ids.index(p["eid"]);l=p["scale"];third=all3["singles"][k]
            ok=p["valid"] and third["valid"]
            cap=dist[k][idx]/l if ok else None
            ex=(dist[k][idx]-all3["view_ranks"][k][0][1])/l if ok else None
            pair_rows.append(dict(indices=[i,j],remaining=k,energy=dict(joint=e["joint"]),third=third,
                third_candidate_radius=cap,third_excess=ex,valid=ok))
        return dict(all_three=all3,pairs=pair_rows)

def triplet_snapshot(s,owner,raw_input):
    from ziwago.organism.trainer_handoff import data_sha256
    index=s["geometry_index"];ranks,g=index.scan(owner,raw_input)
    group=s["pair_group"]
    if group["invalid"] or int(owner.tick_n)!=group["start_tick"]+group["count"]+1:raise RuntimeError("Triplet tick mismatch")
    group["count"]+=1
    current=dict(ranks=ranks,geometry=g,input_sha256=data_sha256(raw_input.detach().flatten()),tick=int(owner.tick_n))
    group["views"].append((current,raw_input.detach().clone()))
    if group["count"]<3:return current,None
    complete=group["views"];group["views"]=[]
    metrics=s["triplet_index"].observe_triplet(complete)
    return current,dict(views=[s for s,_ in complete],energy=metrics)

def joint_accept(r,policy):
    return (r["valid"] and r["noise_valid"] and r["radius"]<=policy.energy_radius and r["ratio"]<=policy.energy_ratio
            and r["conflict"]>=policy.energy_conflict and r["view_cap"]<=policy.energy_view_cap and r["noise_ratio"]<=policy.energy_noise_limit)

def choose_triplet(receipt,policy):
    if receipt is None or receipt["energy"] is None:return None
    e=receipt["energy"];kind=policy.triplet_kind
    if kind=="pair_first_two":
        r=e["pairs"][0]["energy"]["joint"]
        return r["eid"] if joint_accept(r,policy) else None
    if kind=="single_third":
        r=e["all_three"]["singles"][2]
        return r["eid"] if r["valid"] and r["radius"]<=policy.energy_radius and r["ratio"]<=policy.energy_ratio else None
    if kind=="all_three":
        r=e["all_three"]["joint"]
        return r["eid"] if joint_accept(r,policy) else None
    hits=set()
    for pair in e["pairs"]:
        r=pair["energy"]["joint"];third=pair["third"]
        if not pair["valid"] or not joint_accept(r,policy):continue
        if pair["third_candidate_radius"]>policy.energy_view_cap or pair["third_excess"]>policy.triplet_excess:continue
        if third["eid"]!=r["eid"] and third["radius"]<=policy.triplet_alt_radius and third["ratio"]<=policy.triplet_alt_ratio:continue
        hits.add(r["eid"])
    return next(iter(hits)) if len(hits)==1 else None
