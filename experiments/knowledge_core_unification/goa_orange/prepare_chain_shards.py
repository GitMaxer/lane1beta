"""Generate physically separate WISDM FIT/CAL/source and held-audit shards.

Preprocessing only. The later benchmark process opens public/source
shards, commits predictions for every rank arm, then opens the held
intermediate/target audit shard. Pinned exact descriptor SHA. Device
windows remain repeated views of one participant/activity group.
"""
from __future__ import annotations
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from .wisdm_interspace import VERSION,WISDM_SHA
from .benchmark_wisdm_interspace import SEEDS

DESCRIPTOR_SHA="e576fbf211d496a4b448a5f45d11b8cc8771fef955be8e410196415c5b48c316"

def file_hash(p):
    h=sha256()
    with Path(p).open("rb")as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()

def prepare(doc,out):
    digest=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()
    if digest!=DESCRIPTOR_SHA or doc["version"]!=VERSION or doc["inner_sha"]!=WISDM_SHA:
        raise ValueError("pinned official descriptor source")
    out.mkdir(parents=True,exist_ok=True)
    records=doc["rows"];users=sorted({r["person"]for r in records});activities=sorted({r["activity"]for r in records})
    manifest=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed);u=rng.permutation(users);aa=rng.permutation(activities)
        F1,F2,C1,C2,Cf,H=(tuple(map(int,v))for v in (u[:10],u[10:20],u[20:25],u[25:30],u[30:35],u[35:]))
        known=tuple(map(str,aa[:12]));assert sum(map(len,(F1,F2,C1,C2,Cf,H)))==len(set((*F1,*F2,*C1,*C2,*Cf,*H)))
        ids=lambda group,training=False:[r for r in records if r["person"]in group and (not training or r["activity"]in known)]
        for source,target in (("phone","watch"),("watch","phone")):
            public={};audit={}
            def add(name,rows,views,dest):
                dest[name+"_g"]=np.asarray([r["person"]for r in rows],dtype=np.int64)
                dest[name+"_act"]=np.asarray([r["activity"]for r in rows])
                dest[name+"_id"]=np.asarray([f'{r["person"]}:{r["activity"]}'for r in rows])
                for key,view in views:
                    dest[name+"_"+key]=np.asarray([r[view]for r in rows],float).mean(axis=1)
            raw=source+"_raw";mid=source+"_invariant";end=target+"_invariant"
            add("fit1",ids(F1,True),(("x",raw),("y",mid)),public)
            add("fit2",ids(F2,True),(("x",mid),("y",end)),public)
            add("fit_direct",ids((*F1,*F2),True),(("x",raw),("y",end)),public)
            add("cal1",ids(C1),(("x",raw),("y",mid)),public)
            add("cal2",ids(C2),(("x",mid),("y",end)),public)
            add("cal_chain",ids(Cf),(("x",raw),("y",end)),public)
            add("cal_direct",ids((*C1,*C2,*Cf)),(("x",raw),("y",end)),public)
            add("held",ids(H),(("x",raw),),public)
            add("held",ids(H),(("mid",mid),("y",end)),audit)
            name=f"{seed}-{source}"
            pp=out/(name+"-public.npz");ap=out/(name+"-audit.npz")
            np.savez_compressed(pp,**public);np.savez_compressed(ap,**audit)
            manifest.append(dict(seed=seed,source=source,target=target,known_activities=known,
                fit1=F1,fit2=F2,cal1=C1,cal2=C2,cal_chain=Cf,held=H,public=pp.name,audit=ap.name,
                public_sha=file_hash(pp),audit_sha=file_hash(ap),held_rows=len(public["held_g"])))
    m=dict(version="goa.wisdm-chain-shards.v1",descriptor_sha=digest,cases=manifest)
    (out/"manifest.json").write_text(json.dumps(m,sort_keys=True,indent=2)+"\n")
    return m

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--descriptors",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    m=prepare(json.loads(a.descriptors.read_bytes()),a.out)
    print(json.dumps(dict(cases=len(m["cases"]),descriptor_sha=m["descriptor_sha"])))
