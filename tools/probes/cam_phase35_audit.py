"""Independent exact raw cosine, projection certificate and decision audit."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256


def decision(rank,th=.75,margin=.2):
    if len(rank)<2:return None
    (eid,v),(_,runner)=rank[:2]
    return eid if v>=th and v>runner and v-runner>=margin else None


def audit(data):
    assert data["frozen_threshold"]==.75 and data["frozen_margin"]==.2
    total={};by_width={};writes={};index_bytes={};full_ticks=0
    known_admitted=wrong_admitted=unknown_admitted=known_queries=unknown_queries=0
    checks=0;worst_slack=float("inf")
    for row in data["fixtures"]:
        seed,width,n,noise=row["seed"],row["width"],row["load"],row["noise"];ids=row["eids"]
        raw=np.random.default_rng(seed+width*100).normal(size=(n+8,width)).astype(np.float32)
        q=raw+noise*np.random.default_rng(seed+10000).normal(size=raw.shape).astype(np.float32)
        A=raw[:n].astype(np.float64);A/=np.linalg.norm(A,axis=1,keepdims=True)
        for i,w in enumerate(row["writes"]):
            assert ids[i]==w["eid"] and w["input_sha256"]==data_sha256(torch.from_numpy(raw[i]))
            writes[(seed,width,n,w["eid"])]=w["anchor_bytes"]
        full=row["arms"]["full"];full_ticks+=full["physical_ticks"]
        for i,(query,rec) in enumerate(zip(q,full["rows"],strict=True)):
            v=query.astype(np.float64);v/=np.linalg.norm(v)
            score=A@v;rank=sorted(zip(ids,score),key=lambda p:(-p[1],p[0]))
            assert rec["input_sha256"]==data_sha256(torch.from_numpy(query))
            assert [x[0] for x in rec["ranks"]["raw_scan_only"]]==[x[0] for x in rank]
            assert np.allclose([x[1] for x in rec["ranks"]["raw_scan_only"]],[x[1] for x in rank],rtol=0,atol=2e-15)
            d=decision(rank);assert d==rec["chosen_eid"]
            if i<n:
                known_queries+=1;known_admitted+=int(d==ids[i]);wrong_admitted+=int(d is not None and d!=ids[i])
            else:unknown_queries+=1;unknown_admitted+=int(d is not None)
            for name in ("half","three_quarters"):
                target=row["arms"][name]["rows"][i];c=target["certificate"]
                assert target["chosen_eid"]==d and target["actual_output_sha256"]==rec["actual_output_sha256"]
                assert target["mismatch"]==rec["mismatch"] and target["source"]==rec["source"] and target["dht"] is None
                coords=c["coords"];remain=sorted(set(range(width))-set(coords))
                rnk=int(width*(.5 if name=="half" else .75));assert len(coords)==c["rank"]==rnk
                variance=np.mean(A*A,axis=0)-np.mean(A,axis=0)**2
                assert coords==sorted(range(width),key=lambda j:(-variance[j],j))[:rnk]
                projected=A[:,coords];quant=projected.astype(np.float16).astype(np.float64)
                err=np.linalg.norm(projected-quant,axis=1);res=np.linalg.norm(A[:,remain],axis=1)
                upper=quant@v[coords]+err*np.linalg.norm(v[coords])+res*np.linalg.norm(v[remain])+1e-9
                upper_map=dict(c["upper_bounds"])
                assert all(abs(upper_map[eid]-upper[j])<=2e-14 for j,eid in enumerate(ids))
                slack=min(upper_map[eid]-s for eid,s in rank);worst_slack=min(worst_slack,slack)
                assert slack>=0 and not c["bound_violation"]
                exact=dict(c["evaluated_scores"])
                assert all(abs(exact[eid]-dict(rank)[eid])<=2e-15 for eid in exact)
                assert c["exact_evaluations"]==len(exact)<=n and c["bound_evaluations"]==n and c["eligible"]==n
                assert c["index_bytes"]==width*8+n*rnk*2+n*16
                index_bytes[(seed,width,n,name)]=c["index_bytes"]
                for stats in (total.setdefault(name,dict(queries=0,full_evaluations=0,exact_evaluations=0,bound_evaluations=0,zero_exact=0)),
                    by_width.setdefault(str(width),{}).setdefault(name,dict(queries=0,full_evaluations=0,exact_evaluations=0,bound_evaluations=0,zero_exact=0))):
                    stats["queries"]+=1;stats["full_evaluations"]+=n;stats["exact_evaluations"]+=c["exact_evaluations"]
                    stats["bound_evaluations"]+=c["bound_evaluations"];stats["zero_exact"]+=int(c["exact_evaluations"]==0)
                checks+=1
    for stats in list(total.values())+[v for w in by_width.values() for v in w.values()]:
        stats["exact_full_vector_saving"]=1-stats["exact_evaluations"]/stats["full_evaluations"]
    for row in (data["near_tie_controls"] if "near_tie_controls" in data else [data["near_tie_control"]]):
        a=row["exact"]["rows"][0];b=row["certified"]["rows"][0]
        assert a["chosen_eid"] is None and b["chosen_eid"] is None and a["actual_output_sha256"]==b["actual_output_sha256"]
    storage={name:sum(v for k,v in index_bytes.items() if k[-1]==name) for name in total}
    timings={name:dict(scope_seconds=sum(r["arms"][name]["scope_seconds"] for r in data["fixtures"]),
        read_seconds=sum(r["arms"][name]["read_seconds"] for r in data["fixtures"])) for name in ("full","half","three_quarters")}
    return dict(status="AUDITED_CERTIFIED_ACTUAL_NATIVE_SENSORY_DECISIONS",source_sha256=data["source_sha256"],
        matched_decision_checks=checks,actual_writes=len(writes),raw_anchor_tensor_bytes=sum(writes.values()),
        index_tensor_bytes=storage,full_physical_ticks=full_ticks,all_three_physical_ticks=3*full_ticks,
        known_queries=known_queries,correct_identity_admitted=known_admitted,wrong_identity_admitted=wrong_admitted,
        unknown_queries=unknown_queries,unknown_identity_admitted=unknown_admitted,minimum_upper_bound_slack=worst_slack,
        total=total,by_width=by_width,timings=timings,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();result=audit(json.loads(a.input.read_text()))
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
