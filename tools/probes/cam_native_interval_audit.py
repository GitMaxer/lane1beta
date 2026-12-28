"""Independent audit of actual whole-interval native source admission."""
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase26 import independent_ppr
from tools.probes.cam_phase69_audit import oracle as point_oracle

def oracle(rows,q,valid,end,known):
    query=dict(q);b={valid,end}
    for r in rows:
        if r["acquired_at"]>known:continue
        scope=dict(json.loads(r["key"]["context"][6:]))
        if any(d in query and value!=query[d] for d,value in scope.items()):continue
        for v in (r["valid_from"],r["valid_until"]):
            if v is not None and valid<v<end:b.add(v)
    times=sorted(b);parts=[];values=set();common=None;by={x["record_id"]:x for x in rows}
    statuses=[]
    for a,z in zip(times,times[1:]):
        status,support,ids=point_oracle(rows,q,a,known);statuses.append(status)
        if status=="known":values.update(by[i]["value"] for i in support)
        common=set(ids) if common is None else common&set(ids)
        parts.append(dict(start=a,end=z,status=status,supporting_records=support,native_status=status,allowed_ids=ids,unavailable=[]))
    if "conflict" in statuses:status="conflict"
    elif "incomplete_context" in statuses:status="incomplete_context"
    elif "unknown" in statuses:status="incomplete_interval"
    elif len(values)!=1:status="changed"
    elif not common:status="known_interval_requires_chain"
    else:status="known"
    return status,parts,sorted(common) if status=="known" else []

def audit(fixtures):
    samples=[]
    for f in fixtures:
        rows=f["versions"];assert f["initial_restored"] and f["stored"]==len(rows)
        adj={int(i):{int(j):w for j,w in ns.items()} for i,ns in f["resident_edges"].items()}
        stats={}
        for group in ("graph","language"):
            for r in f[group]:
                status,parts,ids=oracle(rows,r["query"],r["valid"],r["end"],r["known"]);d=r["decision"]
                assert status==r["expected"]==d["status"] and parts==d["segments"] and ids==d["allowed_ids"]
                x=stats.setdefault(status,dict(graph=0,language=0,direct_positive=0,ppr_positive=0,vote_positive=0))
                x[group]+=1
                if group=="graph":
                    n=r["unfiltered"];a=r["direct"];p=r["ppr"]
                    assert [(i,s,h) for i,s,h in zip(n["top_episode_ids"],n["top_scores"],n["top_shard_hits"],strict=True) if i in ids][:3]==list(zip(a["top_episode_ids"],a["top_scores"],a["top_shard_hits"],strict=True))
                    assert independent_ppr(adj,zip(a["top_episode_ids"],a["top_scores"]),set(ids))==list(zip(p["ranked_episode_ids"],p["ranked_scores"],strict=True))
                    assert set(p["multi_hop_chain_ids"])<=set(ids) and not p["concept_chain"]
                    assert len(r["receipts"])==2 and r["receipts"][0]["actual_ids"]==a["top_episode_ids"]
                    x["direct_positive"]+=bool(a["top_episode_ids"]);x["ppr_positive"]+=bool(p["ranked_episode_ids"])
                else:
                    assert all(v<=r["raw_votes"].get(t,0)+1e-12 for t,v in r["votes"].items())
                    assert all(set(a["after"])<=set(ids) for a in r["receipts"])
                    x["vote_positive"]+=bool(r["votes"])
                if status!="known":assert not ids
                # Future records cannot influence the current decision.
                trunc=[x for x in rows if x["acquired_at"]<=r["known"]]
                assert oracle(trunc,r["query"],r["valid"],r["end"],r["known"])==(status,parts,ids)
        assert f["eviction"]["before"]["status"]=="known" and f["eviction"]["after"]["status"]=="known_interval_not_resident" and not f["eviction"]["after"]["allowed_ids"]
        samples.append(dict(seed=f["seed"],actual_training_ticks=f["training_ticks"],stores=f["stored"],actual_life_ticks=len({(r["source"],r["tick"]) for r in f["language"]}),statuses=stats))
    assert len({f["source_sha256"] for f in fixtures})==1
    return dict(status="AUDITED_NATIVE_WHOLE_INTERVAL_EVIDENCE",source_sha256=fixtures[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
