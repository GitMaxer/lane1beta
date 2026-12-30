"""Held synthetic morphogenesis and shared bundle controls (not native cognition)."""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from .atlas_benchmark import World
from .experience import Witness, discover, morph_split
from .grounding import Grounding, Key
from .semantic_atlas import Catalog, Refused, _sha


class Stream:
    def __init__(self,seed):
        self.w=World(seed); self.seed=seed; self.i=0
        self.context="synthetic-observation/v1"; self.sensor="fixed-orthogonal64/v1"
    def rows(self,points):
        out=[]
        for x in points:
            self.i+=1
            g=_sha([self.seed,self.i])
            out.append(Witness(g,_sha([g,list(map(float,x))]),self.sensor,self.context,x))
        return out
    def samples(self,k,n):
        return self.rows(self.w.x(k,n))
    def mixed(self,ks,n):
        # Shuffle acquisition order; no class label accompanies any witness.
        x=np.concatenate([self.w.x(k,n) for k in ks])
        return self.rows(x[self.w.rng.permutation(len(x))])
    def birth(self,c,ks,protect=()):
        return discover(c,self.context,self.sensor,self.mixed(ks,72),
                        self.mixed(ks,32),self.samples(4,48),protect=protect)


def _mapping(c,s):
    return {r:int(np.argmin(np.linalg.norm(np.asarray(s.w.centers)-c.chart(r).center,axis=1)))
            for r in c.active()}


def held(c,rows,s):
    mapping=_mapping(c,s)
    out={"n":len(rows),"correct":0,"wrong":0,"unknown":0,"ambiguous":0,"budget":0}
    for k,w in rows:
        r=c.route(w.point,w.context)
        if r.status=="routed":
            out["correct" if mapping[r.candidates[0].chart]==k else "wrong"]+=1
        else: out[{"unknown":"unknown","ambiguous":"ambiguous","compute_budget_exhausted":"budget"}[r.status]]+=1
    return out


def _ground(c,s,width,seed):
    m=Grounding(c.namespace,width,seed=seed)
    theta=m.theta(); frozen=Grounding.restore(m.snapshot())
    n=3 if width==256 else 6
    rows=[]; error_joint=[]; error_direct=[]; refused=[]; cond=[]; before=0; original={}
    start=perf_counter()
    for block in range(4):
        items=[]
        for i in range(n):
            key=Key("episode-"+str(block)+"-"+str(i),s.context,
                    ("agent","relation") if i%2 else ("relation","agent"),1)
            w=s.samples(i%4,1)[0]
            items.append((key,w));rows.append((key,w))
        base=m.digest()
        before+=sum(m.read(c,key)["status"]=="unknown" for key,_ in items)
        try:
            r=m.append(c,items,expected_digest=base);cond.append(r["condition"])
        except Refused as e:
            assert m.digest()==base
            refused.append({"records":len(items),"reason":str(e)})
    append_ms=(perf_counter()-start)*1000
    start=perf_counter()
    for key,w in rows:
        read=m.read(c,key)
        if read["status"]!="candidate":continue
        original[key]=read
        error_joint.append(float(np.linalg.norm(np.asarray(read["point"])-w.point)))
        error_direct.append(float(np.linalg.norm(np.asarray(m.read(c,key,joint=False)["point"])-w.point)))
    read_ms=(perf_counter()-start)*1000
    # Wrong role order (metadata key absent) and raw transform noncommutativity.
    wrong=sum(m.read(c,replace(k,roles=k.roles[::-1]))["status"]=="candidate" for k,_ in rows)
    first=rows[0][0]; order_diff=float(np.linalg.norm(m.basis(first)-m.basis(replace(first,roles=first.roles[::-1]))))
    initial_snapshot=m.snapshot()
    initial_segments=len(json.loads(initial_snapshot)["payload"]["segments"])
    restored=Grounding.restore(initial_snapshot)
    equal=sum(restored.read(c,k)==v for k,v in original.items())
    # Append-only future write cannot change previous bundle reads; also measure
    # a real atlas revision against the same immutable grounding.
    new_key=Key("future-"+str(width),s.context,("witness",),1)
    new_w=s.samples(3,1)[0]; future_refused=False
    try:m.append(c,[(new_key,new_w)],expected_digest=m.digest())
    except Refused:future_refused=True
    retention=sum(m.read(c,k)==v for k,v in original.items())
    return m,original,dict(width=width,attempted=len(rows),admitted=len(original),
        refused=refused,frozen_unknown=sum(frozen.read(c,k)["status"]=="unknown" for k,_ in rows),
        before_unknown=before,theta_unchanged=m.theta()==theta,theta_sha=theta,
        after_joint_correct=sum(e<=1e-8 for e in error_joint),
        after_direct_correct=sum(e<=1e-8 for e in error_direct),
        joint_mean_l2=float(np.mean(error_joint)) if error_joint else None,
        joint_max_l2=max(error_joint) if error_joint else None,
        direct_mean_l2=float(np.mean(error_direct)) if error_direct else None,
        direct_within_point1=sum(e<=.1 for e in error_direct),condition=cond,
        wrong_role_routed=wrong,role_transform_difference=order_diff,
        roundtrip_equal=equal,append_retention=retention,future_refused=future_refused,
        segments=len(json.loads(m.snapshot())["payload"]["segments"]),
        snapshot_bytes=len(m.snapshot().encode()),initial_snapshot_bytes=len(initial_snapshot.encode()),
        bundle_payload_bytes=width*8*initial_segments,flat_payload_bytes=64*8*len(original),
        append_ms=append_ms,read_plus_control_ms=read_ms)


def run(seed):
    s=Stream(seed);c=Catalog("morph-"+str(seed))
    theta=s.w.theta_sha()
    first=s.birth(c,(0,1)); initial=Catalog.restore(c.snapshot())
    # labels are evaluator-only; test rows never enter acquisition or protection.
    queries=[(k,w) for k in range(4) for w in s.samples(k,48)]
    before=held(c,queries,s)
    # Pick fresh guards by actual route, not target labels.
    guard_pool=s.mixed((0,1),12)
    protected=tuple(w for w in guard_pool if c.route(w.point,w.context).status=="routed")
    live1={w.group:c.route(w.point,w.context) for w in protected}
    second=s.birth(c,(2,3),protected)
    after=held(c,queries,s)
    frozen=held(initial,queries,s)
    retained=sum(c.route(w.point,w.context).candidates==live1[w.group].candidates for w in protected)
    ood=[w for w in s.samples(4,48)]
    midpoint=s.rows((s.w.x(0,48)+s.w.x(1,48))/2)
    controls={"ood_routed":sum(c.route(w.point,w.context).status=="routed" for w in ood),
              "ood_n":len(ood),"midpoint_routed":sum(c.route(w.point,w.context).status=="routed" for w in midpoint),
              "midpoint_n":len(midpoint)}
    ground=[]; memories=[]
    for width in (256,512):
        mem,values,meta=_ground(c,s,width,seed+17)
        ground.append(meta);memories.append((mem,values))
    # Refine one already acquired chart with new compatible independent observations.
    r=c.route(s.w.centers[0],s.context)
    revised=False; revision_reason=None
    if r.status=="routed":
        ref=r.candidates[0].chart
        try:
            c.refine(ref,[w.observation() for w in s.samples(0,128)],
                     [w.observation() for w in s.samples(0,48)],
                     [w.observation() for w in s.samples(4,48)])
            revised=True
        except Refused as e:revision_reason=str(e)
    for (m,old),meta in zip(memories,ground):
        meta["atlas_revision_read_equal"]=sum(m.read(c,k)==v for k,v in old.items())
        meta["atlas_revision_performed"]=revised
    # Separate split of a broad initial neighborhood; independent guard and
    # held evaluation. No hidden semantic class label is passed to the split.
    sc=Catalog("split-"+str(seed))
    parent=sc.birth(s.context,[w.observation() for w in s.mixed((0,1),128)],
        [w.observation() for w in s.mixed((0,1),48)],[w.observation() for w in s.samples(4,48)])
    guards=tuple(w for w in s.mixed((0,1),8) if sc.route(w.point,w.context).status=="routed")
    sm=Grounding(sc.namespace,256,seed=seed)
    k=Key("before-split",s.context,("observation",),1)
    sm.append(sc,[(k,guards[0])],expected_digest=sm.digest())
    old=sm.read(sc,k)
    split=morph_split(sc,s.context,s.sensor,s.mixed((0,1),160),s.mixed((0,1),64),
                      s.samples(4,48),protect=guards)
    split["old_bundle_read_equal"]=sm.read(sc,k)==old
    split["parent_archived"]=parent not in sc.active()
    split["held"]=held(sc,[(j,w) for j in (0,1) for w in s.samples(j,48)],s)
    # Attempts with fabricated inferred evidence must be atomic, not silently dropped.
    old_digest=c.digest(); sham=False
    try:
        f=s.samples(4,72);f[0]=replace(f[0],origin="inferred")
        discover(c,s.context,s.sensor,f,s.samples(4,32),s.samples(2,48),protect=protected)
    except Refused:sham=c.digest()==old_digest
    return dict(seed=seed,theta_unchanged=s.w.theta_sha()==theta,theta_sha=theta,
        first=first,second=second,before=before,after=after,frozen=frozen,
        new_spaces=len(c.active()),protected_equal=retained,protected_n=len(protected),
        controls=controls,grounding=ground,split=split,sham_atomic=sham,revision_reason=revision_reason,
        catalog_bytes=len(c.snapshot().encode()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[2051,2052,2053])
    a=p.parse_args()
    result={"scope":"synthetic fixed 64D latent geometry; not native/corpus cognition","seeds":{}}
    for seed in a.seeds:
        r=run(seed);result["seeds"][str(seed)]=r
        print(seed,"births",len(r["first"]["born"]),len(r["second"]["born"]),
              "held",r["before"],r["after"],"split",len(r["split"]["accepted"]),
              "ground",[(g["width"],g["admitted"],g["attempted"],g["after_joint_correct"]) for g in r["grounding"]],flush=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":main()
