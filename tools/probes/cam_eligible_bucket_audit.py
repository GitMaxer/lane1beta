"""Independent actual native candidate scoring and physical consumer receipts."""
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase26 import independent_ppr

def oracle(bank,cue,allowed,mode):
    ns=bank["n_shards"];n=bank["n_blocks"];bl=bank["block_len"];nb=bank["n_lsh_buckets"]
    sources={int(i):v for i,v in bank["sources"].items()};sal={int(i):v for i,v in bank["salience"].items()}
    buckets=[{int(k):v for k,v in shard.items()} for shard in bank["buckets"]]
    codes=sources[cue];scores={};hits={};inspected=0;plans=[]
    lsh=lambda c,p=0:(c[0]*131+c[1]*37+c[2]*7+c[3]+p)%nb
    for s in range(ns):
        q=codes[s%len(codes)];initial={lsh(q),lsh(q,1),(q[4]*131+q[5]*37+q[6]*7+q[7])%nb}
        witness=[[i,lsh(sources[i][s%len(sources[i])])] for i in sorted(allowed)]
        extra={b for _,b in witness}-initial;added=extra if mode=="expand" and len(extra)<=64 else set()
        plans.append(dict(shard=s,initial=sorted(initial),eligible_primary=witness,proposed_extra=sorted(extra),added=sorted(added),budget_limited=len(extra)>64,allowed_count=len(allowed)))
        seen=set()
        for b in sorted(initial|added):
            for i,c,sv in buckets[s].get(b,()):
                inspected+=1
                if i in seen or i not in sal or sal[i]!=sv:continue
                if sources.get(i) and c!=sources[i][s%len(sources[i])]:continue
                seen.add(i)
                if i not in allowed:continue
                if s==1:
                    inactive=[(round(.5*(bl-1))+j*3)%bl for j in range(n)]
                    x={j for j in range(n) if q[j]!=inactive[j]};y={j for j in range(n) if c[j]!=inactive[j]}
                    sim=len(x&y)/len(x|y) if x|y else 0.
                else:sim=sum(a==b for a,b in zip(q,c,strict=True))/n
                if sim>=.25:scores[i]=scores.get(i,0.)+sim*(1.+.05*sv);hits.setdefault(i,set()).add(s)
    ranked=sorted(scores,key=lambda i:(-scores[i],i))[:3]
    return dict(top_episode_ids=ranked,top_scores=[round(scores[i]/ns,4) for i in ranked],top_shard_hits=[len(hits[i]) for i in ranked],
                n_probes_used=2,inspected_records=inspected,flat_scan_records=len(sal)*ns,speedup_vs_flat_scan=round(len(sal)*ns/inspected,3) if inspected else None),plans
def audit(fixtures):
    samples=[]
    for f in fixtures:
        assert f["initial_restored"] and f["stored"]==f["load"]
        adj={int(i):{int(j):v for j,v in ns.items()} for i,ns in f["bank"]["adjacency"].items()}
        out={m:dict(graph=0,positive_direct=0,positive_ppr=0,inspected_records=0,extra_buckets=0,life_ticks=0,positive_language=0,vote_mass=0.,known=0) for m in ("native","expand")}
        for r in f["graph"]:
            assert r["arms"]["native"]["decision"]==r["arms"]["expand"]["decision"]
            for m,a in r["arms"].items():
                d=a["decision"];allow=set(d["allowed_ids"]);expected,plans=oracle(f["bank"],r["cue"],allow,m)
                assert a["direct"]==expected and a["expansions"]==plans
                p=a["ppr"];assert independent_ppr(adj,zip(expected["top_episode_ids"],expected["top_scores"]),allow)==list(zip(p["ranked_episode_ids"],p["ranked_scores"],strict=True))
                assert set(p["multi_hop_chain_ids"])<=allow and not p["concept_chain"]
                stats=out[m];stats["graph"]+=1;stats["known"]+=d["status"]=="known";stats["positive_direct"]+=bool(expected["top_episode_ids"])
                stats["positive_ppr"]+=bool(p["ranked_episode_ids"]);stats["inspected_records"]+=expected["inspected_records"]
                stats["extra_buckets"]+=sum(len(x["added"]) for x in plans)
        for r in f["life"]:
            assert r["arms"]["native"]["decision"]==r["arms"]["expand"]["decision"]
            assert [x["tick"] for x in r["arms"]["native"]["rows"]]==[x["tick"] for x in r["arms"]["expand"]["rows"]]
            for m,a in r["arms"].items():
                allow=set(a["decision"]["allowed_ids"])
                for p in a["receipts"]:
                    if p.get("kind")=="language":assert set(p["after"])<=allow
                    elif p.get("kind")=="ppr":assert set(p["seeds"]+p["ranked_ids"]+p["chain"])<=allow
                    else:assert set(p["actual_ids"])<=allow
                for row in a["rows"]:
                    if not allow:assert not row["votes"]
                    stats=out[m];stats["life_ticks"]+=1;stats["positive_language"]+=bool(row["votes"]);stats["vote_mass"]+=sum(row["votes"].values())
        samples.append(dict(seed=f["seed"],load=f["load"],training_ticks=f["actual_training_ticks"],arms=out))
    assert len({f["source_sha256"] for f in fixtures})==1
    return dict(status="AUDITED_NATIVE_ELIGIBLE_BUCKET_EXPANSION",source_sha256=fixtures[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
