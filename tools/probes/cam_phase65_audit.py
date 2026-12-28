"""Independent native PPR exact ranking recurrence and normalization-accounting audit."""
import argparse,json,statistics,math
from pathlib import Path
def normalize(ordered):
    total=sum(w for _,w in ordered)
    if not math.isfinite(total):
        scale=max(w for _,w in ordered);ordered=[(j,w/scale) for j,w in ordered];total=sum(w for _,w in ordered)
    return [(v,w/max(1e-6,total)) for v,w in ordered]

def concept_oracle(adj,owners,q):
    seeds=list(owners.get(str(q["seed_episode_ids"][0]),[]))
    if not adj or not seeds:return []
    alpha=.85;p0={c:1./len(seeds) for c in seeds};p=dict(p0);parent={c:c for c in seeds}
    for _ in range(q["max_iters"]):
        nxt={c:(1.-alpha)*v for c,v in p0.items()}
        for u,pu in sorted(p.items()):
            ns=normalize(sorted(adj.get(u,{}).items()));flow=alpha*pu
            if not ns:nxt[u]=nxt.get(u,0.)+flow
            for v,w in ns:
                nxt[v]=nxt.get(v,0.)+flow*w
                if v not in parent:parent[v]=u
        p=nxt
    best=[];best_score=-1.
    for end,score in sorted(p.items()):
        if end in seeds:continue
        path=[end];cur=end
        while cur in parent and parent[cur]!=cur:cur=parent[cur];path.append(cur)
        cand=list(reversed(path))[:8];s=(10. if len(cand)>=3 else 1.)*sum(p.get(v,0.) for v in cand[1:])
        if s>best_score:best_score=s;best=cand
    return best if best else [min(seeds)]

def expected(adj,allowed,q):
    seed=q["seed_episode_ids"][0];p={seed:1.};alpha=.85
    for _ in range(q["max_iters"]):
        nxt={seed:1-alpha}
        for u,pu in sorted(p.items()):
            if pu<1e-6:continue
            ns=sorted((int(v),w) for v,w in adj.get(str(u),{}).items() if int(v) in allowed)
            if not ns:nxt[u]=nxt.get(u,0.)+alpha*pu;continue
            ss=normalize(ns)
            source_flow=alpha*pu
            for j,w in ss:nxt[j]=nxt.get(j,0.)+source_flow*w
        p=nxt
    return [(i,round(v,5)) for i,v in sorted(p.items(),key=lambda z:(-z[1],z[0]))[:q["top_k"]]]

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1;samples=[]
    totals=dict(actual_records=0,actual_training_ticks=0,unique_queries=0,matched_total_runs=0,normalizer_plain=0,normalizer_observe=0,normalizer_compiled=0,stale_rejects=0)
    for r in rows:
        totals["actual_records"]+=r["load"];totals["actual_training_ticks"]+=r["actual_training_ticks"];totals["stale_rejects"]+=r["stale_rejected"]
        samples_context={}
        for name,c in r["contexts"].items():
            allowed=set(r["resident_ids"]) if c["allowed"] is None else set(c["allowed"])
            for q,v in zip(c["queries"],c["results"],strict=True):
                ranked=list(zip(v["ranked_episode_ids"],v["ranked_scores"],strict=True));oracle=expected(r["adjacency"],allowed,q)
                assert ranked==oracle
                assert not set(v["multi_hop_chain_ids"])-allowed
                assert v["concept_chain"]==(concept_oracle(r["concept_adjacency"],r["episode_concepts"],q) if c["allowed"] is None else [])
            n=len(c["queries"]);totals["unique_queries"]+=n
            times={m:statistics.median(v["query_seconds"] for v in x) for m,x in c["timing"].items()}
            setup={m:statistics.median(v["setup_seconds"] for v in x) for m,x in c["timing"].items()}
            calls={m:sum(v["normalization_calls"] for v in x) for m,x in c["timing"].items()}
            assert calls["compiled"]<=calls["observe"]==calls["plain"]
            assert all(set(order)=={"plain","observe","compiled"} for order in c["benchmark_orders"])
            totals["matched_total_runs"]+=sum(len(x)*n for x in c["timing"].values())
            totals["normalizer_plain"]+=calls["plain"];totals["normalizer_observe"]+=calls["observe"];totals["normalizer_compiled"]+=calls["compiled"]
            samples_context[name]=dict(unique_queries=n,query_seconds=times,setup_seconds=setup,normalizer_calls=calls,build_seconds=c["build_seconds"],
                accounted_bytes=c["accounted_bytes"],query_speed_ratio=times["observe"]/times["compiled"],plain_query_ratio=times["plain"]/times["compiled"],plain_setup_query_ratio=(setup["plain"]+times["plain"])/(setup["compiled"]+times["compiled"]))
        samples.append(dict(seed=r["seed"],load=r["load"],contexts=samples_context))
    return dict(status="AUDITED_NATIVE_EXACT_PPR_ADJACENCY",source_sha256=rows[0]["source_sha256"],samples=samples,totals=totals,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
