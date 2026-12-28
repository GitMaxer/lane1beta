"""Pure historical exact-score benchmark; no native owner, asset or file API."""
import json
import random
import resource
import statistics
import time

from tools.probes.deep_research.historical_exact_dht import HistoricalExactDHT, HistoricalRow


def scalar_oracle(rows,q,bl,k):
    n=len(q[0]);out=[]
    for row in rows:
        acc=0.;hits=0
        for s,(u,v) in enumerate(zip(q,row.original_codes,strict=True)):
            if s==1:
                inactive=round(.5*(bl-1))
                a={j for j,x in enumerate(u) if x!=(inactive+3*j)%bl}
                b={j for j,x in enumerate(v) if x!=(inactive+3*j)%bl}
                union=a|b
                sim=len(a&b)/len(union) if union else 0.
            else:
                sim=sum(int(a==b) for a,b in zip(u,v,strict=True))/n
            if sim>=.25:
                acc+=sim*(1.+.05*row.salience);hits+=1
        if hits:out.append((row.episode_id,acc,hits))
    return tuple(sorted(out,key=lambda r:(-r[1],r[0]))[:k])


def scalar_window(rows,queries,bl,k,dedup):
    cache={};out=[]
    for q in queries:
        if dedup and q in cache:result=cache[q]
        else:
            result=scalar_oracle(rows,q,bl,k)
            if dedup:cache[q]=result
        out.append(result)
    return tuple(out)


def main():
    report=[]
    for capacity in (32,64,512,1024):
        rng=random.Random(5860+capacity);s=4;n=16;bl=64
        rows=tuple(HistoricalRow(3*i,tuple(tuple(rng.randrange(bl) for _ in range(n)) for _ in range(s)),
                                 rng.uniform(-1.,1.)) for i in range(capacity))
        t=time.perf_counter_ns()
        h=HistoricalExactDHT(rows,source_receipt_sha256="b"*64,shards=s,blocks=n,block_len=bl)
        build_ms=(time.perf_counter_ns()-t)/1e6
        seeds=tuple(row.original_codes for row in rows[:12])
        for workload,queries in (("distinct12",seeds),("repeated24_unique6",tuple(q for q in seeds[:6] for _ in range(4)))):
            expect=scalar_window(rows,queries,bl,5,False)
            samples={key:[] for key in ("scalar","scalar_dedup","packed","packed_dedup")}
            checks=0
            stats={}
            for rep in range(3):
                order=tuple(samples) if rep%2==0 else tuple(reversed(samples))
                for arm in order:
                    t=time.perf_counter_ns()
                    if arm.startswith("scalar"):
                        got=scalar_window(rows,queries,bl,5,arm.endswith("dedup"))
                    else:
                        result=h.query_window(queries,expected_snapshot_sha256=h.snapshot_sha256,top_k=5,
                                              deduplicate=arm.endswith("dedup"))
                        got=tuple(r.hits for r in result.receipts)
                        stats[arm]={"scored_residents":result.scored_residents,"score_work":result.score_work}
                    samples[arm].append(time.perf_counter_ns()-t)
                    assert got==expect
                    checks+=len(queries)
            report.append(dict(capacity=capacity,workload=workload,queries=len(queries),unique=len(set(queries)),
                               logical_index_estimate_bytes=h.index_estimate_bytes,build_ms=build_ms,
                               median_ms={k:statistics.median(v)/1e6 for k,v in samples.items()},
                               raw_ns=samples,exact_query_comparisons=checks,work=stats))
    print(json.dumps(dict(method="pure synthetic fixed immutable rows; direct scalar has no receipt hashing, packed includes query validation+receipt hashes; 3 alternating repetitions; no native/LSH/owner/asset",rows=report,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))


if __name__=="__main__":
    main()
