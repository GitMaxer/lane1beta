"""Held numerical/structural experiments. Not native semantic or-energy qualification."""
from __future__ import annotations

import argparse
from dataclasses import asdict,replace
import itertools
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np

from .atlas_benchmark import World
from .morph_benchmark import Stream
from .grounding import Grounding,Key
from .metric_geometry import pairwise_sq,dimension_report,movement_cost
from .resonant_binding import RoleEpisode,learn_layout,choose_width,ResonantMemory,MetabolicState,fwht
from .semantic_atlas import Catalog,Candidate,Route,Policy,Refused,_vec,_sha

HIGH=MetabolicState(.95,.10)
LOW=MetabolicState(.50,.50)
REST=MetabolicState(.10,.85)
PATHS=(("actor","action"),("action","actor"),("object","state"),("state","object"),
       ("cause","effect"),("effect","cause"))


def episodes(seed,context,revision=1):
    """Fit/cal/held independent declared synthetic groups; hold out two role combinations."""
    rng=np.random.default_rng(seed+100*revision)
    groups=((0,1),(2,3),(4,5)) if revision==1 else ((0,2),(1,4),(3,5))
    combos=list(itertools.product(*groups))
    seen=combos[1:7];held_only=(combos[0],combos[-1])
    i=0
    def make(paths,partition):
        nonlocal i
        i+=1;g=_sha([seed,revision,partition,i])
        return RoleEpisode(g,_sha([g,paths]),context,tuple(PATHS[j] for j in paths))
    def batch(n_easy,n_hard,subset,partition):
        return [make(subset[int(rng.integers(len(subset)))],partition) for _ in range(n_easy)]+[
            make(tuple(rng.permutation(6).tolist()),partition) for _ in range(n_hard)]
    fit=batch(48,24,seen,"fit")
    cal=batch(24,12,seen,"cal")
    held=batch(24,24,held_only,"held")
    return fit,cal,held


def route_reference(c,point,context,budget=2):
    """Exact pre-Stage4 scalar routing control (including original margin)."""
    point=_vec(point);candidates=[];possible=[];coarse_rejected=0
    for r in c.active():
        ch=c.chart(r)
        if ch.context!=context:continue
        center,projection,extent=c._geometry(r)
        delta=np.asarray(point)-center
        if np.linalg.norm(delta)>extent*(1+1e-12):coarse_rejected+=1
        else:possible.append((r,delta,projection))
    if len(possible)>c.policy.max_exact:
        return Route(c.namespace,context,"compute_budget_exhausted",(),None,coarse_rejected,0,len(possible))
    for r,delta,projection in possible:
        ch=c.chart(r);coords=_vec(delta@projection);score=float(np.linalg.norm(coords))/np.sqrt(64)/ch.radius
        if score<=1:
            s=ch.support()
            candidates.append(Candidate(r,coords,score,(s["coverage"],s["false_accept"],s["positive_groups"],s["negative_groups"]),
                                        tuple(l.id for l in c._links.values() if l.source==r)))
    candidates.sort(key=lambda c:(c.relative_radius,c.chart))
    status="unknown" if not candidates else "routed"
    if len(candidates)>1 and candidates[1].relative_radius-candidates[0].relative_radius<=c.policy.ambiguity:status="ambiguous"
    return Route(c.namespace,context,status,tuple(candidates[:budget]),len(candidates),coarse_rejected,len(possible),0)


def _time(fn,n=3):
    vals=[];out=None
    for _ in range(n):
        t=perf_counter();out=fn();vals.append((perf_counter()-t)*1e3)
    return median(vals),out


def metric_trial(seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(1024,64))
    def direct(a):
        return np.concatenate([np.einsum("ijk,ijk->ij",d,d) for d in
            (a[i:i+32,None,:]-a[None,:,:] for i in range(0,len(a),32))])
    def raw(a):
        n=(a*a).sum(1);return n[:,None]+n[None,:]-2*a@a.T
    t1,a=_time(lambda:direct(x));t2,b=_time(lambda:pairwise_sq(x));t3,g=_time(lambda:raw(x))
    np.fill_diagonal(a,np.inf);np.fill_diagonal(b,np.inf)
    # Large common offset and one remote outlier stress the cancellation fallback.
    rare=np.vstack([np.zeros((1,64)),1e8+rng.normal(0,.001,(96,64)),np.full((1,64),-1e8)])
    dist=direct(rare);stable=pairwise_sq(rare);naive=raw(rare)
    mask=~np.eye(len(rare),dtype=bool)
    # Geometry is six-dimensional even when represented in 64/256/512 arrays.
    u=np.linalg.qr(rng.normal(size=(64,6)))[0]
    f=rng.normal(size=(160,6))@u.T;h=rng.normal(size=(80,6))@u.T
    ranks={}
    for width in (64,256,512):
        transform=lambda a:a if width==64 else np.stack([fwht(np.pad(row,(0,width-64))) for row in a])
        ranks[str(width)]=dimension_report(transform(f),transform(h))
    tri=rng.dirichlet([1,1,1],size=120)
    ranks["triad"]=dimension_report(tri[:80],tri[80:])
    return {"n":1024,"width":64,"direct_ms":t1,"stable_gram_ms":t2,"raw_gram_ms":t3,
        "max_normal_abs_error":float(np.max(np.abs(a[~np.eye(len(x),dtype=bool)]-b[~np.eye(len(x),dtype=bool)]))),
        "nearest_equal":int(np.sum(a.argmin(1)==b.argmin(1))),"nearest_n":len(x),
        "adversarial_max_abs_error":float(np.max(np.abs(dist-stable))),
        "adversarial_max_relative_error":float(np.max(np.abs(dist[mask]-stable[mask])/dist[mask])),
        "adversarial_near_max_abs_error":float(np.max(np.abs(dist[1:-1,1:-1]-stable[1:-1,1:-1]))),
        "raw_adversarial_zero_or_negative_nonself":int(np.sum((naive<=0)&mask)),
        "stable_adversarial_zero_or_negative_nonself":int(np.sum((stable<=0)&mask)),
        "dimension":ranks,"cost_example":movement_cost([0,0],[3,4],speed=[1,1])}


def route_trial(seed,n=70):
    w=World(seed);rng=np.random.default_rng(seed+40)
    c=Catalog("route-"+str(seed),Policy(min_fit=24,min_cal=12,min_negative=12,radius_factors=(2.,3.,4.)))
    centers=rng.normal(size=(n,64));centers=centers/np.linalg.norm(centers,axis=1,keepdims=True)*30
    point=lambda k,num:centers[k]+rng.normal(0,.025,(num,64))
    for k in range(n):c.birth(w.ctx,w.obs(point(k,32)),w.obs(point(k,16)),w.obs(point((k+1)%n,16)))
    q=[x for k in range(n) for x in point(k,3)]+list(rng.normal(size=(n,64))*10)
    before=c.digest()
    ref=[route_reference(c,x,w.ctx) for x in q];fast=[c.route(x,w.ctx) for x in q]
    tf,_=_time(lambda:[c.route(x,w.ctx) for x in q])
    tr,_=_time(lambda:[route_reference(c,x,w.ctx) for x in q])
    return {"active_charts":n,"n":len(q),"exact_route_equal":sum(a==b for a,b in zip(ref,fast)),
            "fast_ms":tf,"reference_ms":tr,"state_unchanged":before==c.digest(),
            "fast_status":{k:sum(r.status==k for r in fast) for k in set(r.status for r in fast)},
            "all_exact_evaluations":sum(r.exact_evaluated for r in fast)}


def _fixed_choice(layout,paths):
    for w in (256,512):
        if len(paths)>w//64:continue
        slots=[int(_sha([layout.namespace,layout.context,p])[:16],16)%(w//64) for p in paths]
        if len(set(slots))==len(slots):return w
    return None


def _round_robin_choice(layout,paths):
    for w in (256,512):
        if len(paths)>w//64:continue
        vocab=sorted(p for p,k in layout.width(w).slots)
        slots={p:i%(w//64) for i,p in enumerate(vocab)}
        if all(p in slots for p in paths) and len({slots[p] for p in paths})==len(paths):return w
    return None


def role_trial(seed):
    s=Stream(seed);c=Catalog("resonance-"+str(seed))
    s.birth(c,(0,1,2,3))
    fit,cal,test=episodes(seed,s.context)
    l=learn_layout(c.namespace,s.context,fit,cal);mem=ResonantMemory(c.namespace,s.context);theta=mem.theta()
    mem.install(l,expected_digest=mem.digest())
    planners=[]
    for e in test:
        a=choose_width(l,e.paths,HIGH);b=choose_width(l,e.paths,LOW)
        planners.append((len(e.paths),a["width"],b["width"],_fixed_choice(l,e.paths),_round_robin_choice(l,e.paths)))
    metric={"held_n":len(test),"high_256":sum(t[1]==256 for t in planners),
        "high_512":sum(t[1]==512 for t in planners),"high_refused":sum(t[1] is None for t in planners),
        "low_256":sum(t[2]==256 for t in planners),"low_refused":sum(t[2] is None for t in planners),
        "fixed_hash_256":sum(t[3]==256 for t in planners),"fixed_hash_512":sum(t[3]==512 for t in planners),
        "fixed_hash_refused":sum(t[3] is None for t in planners),
        "static_round_robin_256":sum(t[4]==256 for t in planners),
        "static_round_robin_512":sum(t[4]==512 for t in planners),
        "static_round_robin_refused":sum(t[4] is None for t in planners),
        "unconstrained_flat_pack_256":sum(t[0]<=4 for t in planners),
        "unconstrained_flat_pack_512":sum(4<t[0]<=8 for t in planners)}
    old={w:Grounding(c.namespace,w,seed=seed+17) for w in (256,512)}
    records=[];refused=[];errors=[];legacy_refused=[];n=0
    for j,e in enumerate(test[:3]+test[-2:]):
        items=[]
        for i,path in enumerate(e.paths):
            # Fresh episode witnesses; not role fit/cal or held planning data.
            n+=1;key=Key("new-identity-"+str(n),s.context,path,1);w=s.samples(i%4,1)[0]
            items.append((key,w))
        base=mem.digest()
        try:
            r=mem.append(c,items,HIGH,expected_digest=base)
            if r["status"]!="qualified":
                refused.append({"n":len(items),"reason":r["reasons"]});continue
        except Refused as e:
            assert mem.digest()==base;refused.append({"n":len(items),"reason":str(e)});continue
        width=r["width"];errors.append(r["max_ambient_error"])
        records.extend((key,w,width) for key,w in items)
        try:old[width].append(c,items,expected_digest=old[width].digest())
        except Refused as e:legacy_refused.append({"n":len(items),"reason":str(e)})
    frozen=mem.digest()
    before={key:mem.read(c,key,HIGH) for key,w,width in records}
    low=[mem.read(c,key,LOW) for key,w,width in records]
    rest=[mem.read(c,key,REST) for key,w,width in records]
    after={key:mem.read(c,key,HIGH) for key,w,width in records}
    same_state=mem.digest()==frozen
    qualified=[(k,w,width) for k,w,width in records if k in old[width]._index]
    timings=[]
    for width in (256,512):
        keys=[k for k,w,v in qualified if v==width]
        if not keys:continue
        fast_ms,_=_time(lambda:[mem.read(c,k,HIGH) for k in keys])
        legacy_ms,legacy=_time(lambda:[old[width].read(c,k) for k in keys])
        # Strong cached linear-inverse reference. Only numeric decode, NOT
        # chart digest/provenance checks; compare numeric decode against FWHT.
        segs=[seg for seg in old[width]._segments]
        decode_mats=[np.linalg.pinv(old[width]._design(seg.entries)[0]) for seg in segs]
        pinv_bytes=sum(x.nbytes for x in decode_mats)
        numeric_ms,_=_time(lambda:[mat@np.asarray(seg.bundle) for mat,seg in zip(decode_mats,segs)],5)
        new_segs=[seg for seg in mem._segments if seg.width==width]
        fwht_ms,_=_time(lambda:[mem._decoded(seg) for seg in new_segs],5)
        timings.append({"width":width,"n":len(keys),"fast_read_ms":fast_ms,"stage3_read_ms":legacy_ms,
            "cached_pinv_numeric_segments":len(segs),"cached_pinv_numeric_ms":numeric_ms,
            "cached_pinv_bytes":pinv_bytes,"fwht_decode_segments":len(new_segs),"fwht_decode_ms":fwht_ms,
            "legacy_equal_to_1e8":sum(int(np.linalg.norm(np.asarray(x["point"])-before[k]["point"])<=1e-8) for k,x in zip(keys,legacy))})
    # Second independent layout revision changes the role topology; old segment
    # retains original immutable layout. No learned relation ID is rewritten.
    f2,c2,_=episodes(seed,s.context,revision=2)
    l2=learn_layout(c.namespace,s.context,f2,c2,revision=2)
    mem.install(l2,expected_digest=mem.digest())
    roundtrip=ResonantMemory.restore(mem.snapshot())
    retention=sum(mem.read(c,k,HIGH)==v for k,v in before.items())
    restored=sum(roundtrip.read(c,k,HIGH)==v for k,v in before.items())
    wrong=sum(mem.read(c,replace(k,roles=k.roles[::-1]),HIGH)["status"]=="candidate" for k in before)
    # Policy must fail closed on a duplicate role and an unlearned path.
    controls=[choose_width(l,(PATHS[0],PATHS[0]),HIGH),choose_width(l,(("unknown",),),HIGH)]
    return {"seed":seed,"layout":asdict(l),"revision2":asdict(l2),"layout_slots_changed":l.width(256).slots!=l2.width(256).slots,
        "planning":metric,"attempted_entries":n,"admitted":len(records),"refused":refused,"legacy_refused":legacy_refused,
        "max_ambient_error":max(errors) if errors else None,"low_candidate":sum(r["status"]=="candidate" for r in low),
        "low_deferred":sum(r["status"]=="deferred_metabolic_budget" for r in low),
        "rest_deferred":sum(r["status"]=="deferred_metabolic_budget" for r in rest),
        "high_recovery_equal":sum(after[k]==v for k,v in before.items()),"read_state_unchanged":same_state,
        "theta_unchanged":theta==mem.theta(),"historical_layout_read_equal":retention,"roundtrip_read_equal":restored,
        "wrong_role_key_routed":wrong,"controls":controls,"timings":timings,
        "bundle_bytes":sum(seg.width*8 for seg in mem._segments),"flat_coordinate_bytes":64*8*len(records),
        "snapshot_bytes":len(mem.snapshot().encode())}


def stress_layout(seed):
    """Follow-up after main favorable panel: arbitrary opaque role naming.

    Four conflict families of two roles. Name-to-family assignment is randomized
    independently of fitting and the two withheld easy combinations. No tuning
    of the learner or policy. Full layout still fits in 512D by construction.
    """
    rng=np.random.default_rng(seed)
    paths=tuple(("opaque-role-"+str(i),) for i in range(8))
    groups=np.asarray(rng.permutation(8)).reshape(4,2).tolist()
    combos=list(itertools.product(*groups))
    seen=combos[1:-1];novel=(combos[0],combos[-1])
    ctx="permuted-role-graph/v1";ns="stress-"+str(seed);i=0
    def make(js,part):
        nonlocal i
        i+=1;g=_sha([seed,part,i])
        return RoleEpisode(g,_sha([g,list(map(int,js))]),ctx,tuple(paths[j] for j in js))
    def batch(n_easy,n_wide,choices,part):
        return [make(choices[int(rng.integers(len(choices)))],part) for _ in range(n_easy)]+[
            make(rng.permutation(8),part) for _ in range(n_wide)]
    f=batch(84,20,seen,"fit");c=batch(28,12,seen,"cal");h=batch(40,20,novel,"held")
    l=learn_layout(ns,ctx,f,c)
    counters={"held_n":len(h),"easy_n":40,"wide_n":20}
    decisions={"learned":[],"fixed_hash":[],"round_robin":[],"flat_pack":[],"learned_low":[]}
    for e in h:
        decisions["learned"].append(choose_width(l,e.paths,HIGH)["width"])
        decisions["learned_low"].append(choose_width(l,e.paths,LOW)["width"])
        decisions["fixed_hash"].append(_fixed_choice(l,e.paths))
        decisions["round_robin"].append(_round_robin_choice(l,e.paths))
        decisions["flat_pack"].append(256 if len(e.paths)<=4 else 512)
    for name,v in decisions.items():
        counters[name]={"256":v.count(256),"512":v.count(512),"refused":v.count(None),
                        "easy_256":v[:40].count(256),"easy_escalated":v[:40].count(512),
                        "easy_refused":v[:40].count(None)}
    return {"seed":seed,"coactivation_families":groups,"layout":asdict(l),"results":counters}


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[2061,2062,2063])
    p.add_argument("--stress-only",action="store_true");a=p.parse_args()
    out={"scope":"synthetic geometry and coactivation; real native qualification separate","seeds":{}}
    for seed in a.seeds:
        if a.stress_only:
            r=stress_layout(seed);out["seeds"][str(seed)]=r;print(seed,r["results"],flush=True);continue
        m=metric_trial(seed);r=route_trial(seed);v=role_trial(seed)
        out["seeds"][str(seed)]={"metrics":m,"routes":r,"resonance":v}
        print(seed,"pairwise",round(m["direct_ms"],3),round(m["stable_gram_ms"],3),
              "routes",r["exact_route_equal"],r["n"],round(r["reference_ms"]/r["fast_ms"],2),
              "planning",v["planning"],"memory",v["admitted"],v["attempted_entries"],flush=True)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))

if __name__=="__main__":main()
