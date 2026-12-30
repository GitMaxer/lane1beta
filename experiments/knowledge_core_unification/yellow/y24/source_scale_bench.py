"""Read-only Q8 fixture source qualification benchmark, not native runtime.

Use the previously verified Y19 per-instance adaptive qualifier. Compare exact
status, slot, evidence digest and permit freshness against pinned original.
No optimizer, owner, native row or inference modifications.
"""
import argparse,json,statistics,time
from pathlib import Path
import oct_panel as op
import relation_writer as rw
import adaptive
from slot_index import ORIGINAL
def req(v,m):
    if not v:raise RuntimeError(m)
def run():
    events=op.queries();facts=op.facts();qr,registry,rec=rw.registries(events,facts)
    # Exact current holdings + supported witnessed ninth (no relation).
    ids=[e.source_id for e in events if e.split=="held_wrapper"]+["neg-ninth"]
    queries=[(sid,qr,*rec[sid],"partner")for sid in ids]
    acc=adaptive.AdaptiveQualifier(registry)
    def stock():return [ORIGINAL(registry,q,a,b,k)for _,q,a,b,k in queries]
    def fast():
        with acc.scope():return [registry._qualify(q,a,b,k)for _,q,a,b,k in queries]
    def timed(fn):
        t=time.perf_counter();v=fn();return v,time.perf_counter()-t
    def phase(name):
        times=[[],[]];results=None
        for i in range(3):
            order=((stock,fast)if i%2==0 else(fast,stock));out={}
            for fn in order:
                data,sec=timed(fn);out[fn.__name__]=data;times[0 if fn is stock else 1].append(sec)
            req(out["stock"]==out["fast"],"exact source status/slot/evidence parity")
            results=out["stock"]
        med=[statistics.median(v)for v in times]
        return dict(phase=name,queries=len(queries),exact_comparisons=3*len(queries),stock_seconds=times[0],adaptive_seconds=times[1],median_stock=med[0],median_adaptive=med[1],median_speedup=med[0]/med[1],statuses={k:sum(r[0]==k for r in results)for k in sorted({r[0]for r in results})})
    try:
        initial=phase("current")
        qid="held-0-0-giver";a,b=rec[qid];args=(qr,a,b,"partner")
        status,p=registry.qualify(*args);req(status=="QUALIFIED" and p and registry.current(p,*args),"actual qualified permit")
        with acc.scope():req(registry.current(p,*args),"adaptive honors original current permit")
        revsid="Q8-fact-east archive-1-0"
        witness=[x for x in registry.sources._occ.values()if x.source_id==revsid and x.role=="context"]
        req(len(witness)==1,"exact revoked witness")
        registry.sources.revoke(witness[0].occurrence_id)
        qr.revoke(b.occurrence_id)
        req(not registry.current(p,*args),"revoked query invalidates previous native permit")
        with acc.scope():req(not registry.current(p,*args),"optimized revoked permit parity")
        registry.release(p)
        revoked=phase("revoked query and one independent fact")
        req("_qualify"not in vars(registry) and not registry._issued,"instance hook and permit restored")
        return dict(fact_observations=len(facts),query_occurrences=len(qr._occ),fact_occurrences=len(registry.sources._occ),phases=[initial,revoked],exact_comparisons=initial["exact_comparisons"]+revoked["exact_comparisons"],native_owner_created=False,execution_permitted=False)
    finally:registry.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=run()
    with a.out.open("x")as f:json.dump(o,f,indent=2,sort_keys=True);f.write("\n")
    print(o)
if __name__=="__main__":main()
