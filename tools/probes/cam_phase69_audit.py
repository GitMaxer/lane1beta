"""Independent audit of actual context-qualified native source admission."""
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase26 import independent_ppr

def oracle(rows,q,valid,known):
    query=dict(q);known_rows={x["record_id"]:x for x in rows if x["acquired_at"]<=known}
    groups={}
    for x in known_rows.values():
        if x["valid_from"]<=valid and (x["valid_until"] is None or valid<x["valid_until"]):
            context=x["key"]["context"]
            assert context.startswith("camq1:")
            qualifiers=dict(json.loads(context[6:]))
            if any(d in query and value!=query[d] for d,value in qualifiers.items()):continue
            groups.setdefault(context,[]).append(x)
    matched=[];pending=[]
    for context,records in groups.items():
        suppressed=set()
        for row in records:
            todo=list(row["supersedes"])
            while todo:
                prior=todo.pop();old=known_rows[prior];assert row["key"]==old["key"]
                if prior not in suppressed:suppressed.add(prior);todo.extend(old["supersedes"])
        active=[r for r in records if r["record_id"] not in suppressed]
        if set(dict(json.loads(context[6:])))<=set(query):matched.extend(active)
        else:pending.extend(active)
    values={x["value"] for x in matched}
    if len(values)>1:status="conflict"
    elif pending:status="incomplete_context"
    elif values and None not in values:status="known"
    else:status="unknown"
    supported=sorted(x["record_id"] for x in matched+pending)
    ids=sorted(x["episode_id"] for x in matched) if status=="known" else []
    return status,supported,ids

def audit(fixtures):
    samples=[]
    for f in fixtures:
        rows=f["versions"];assert f["initial_restored"] and f["stored"]==len(rows)
        adj={int(i):{int(j):w for j,w in ns.items()} for i,ns in f["resident_edges"].items()}
        stats={}
        for group in ("graph","language"):
            for r in f[group]:
                status,support,ids=oracle(rows,r["query"],r["valid"],r["known"]);d=r["decision"]
                assert status==r["expected"]==d["status"] and support==d["supporting_records"] and ids==d["allowed_ids"]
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
                assert oracle(trunc,r["query"],r["valid"],r["known"])==(status,support,ids)
        assert f["eviction"]["before"]["status"]=="known" and f["eviction"]["after"]["status"]=="known_not_resident" and not f["eviction"]["after"]["allowed_ids"]
        samples.append(dict(seed=f["seed"],actual_training_ticks=f["training_ticks"],stores=f["stored"],actual_life_ticks=len({(r["source"],r["tick"]) for r in f["language"]}),statuses=stats))
    assert len({f["source_sha256"] for f in fixtures})==1
    return dict(status="AUDITED_NATIVE_EXPLICIT_QUALIFIERS",source_sha256=fixtures[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
