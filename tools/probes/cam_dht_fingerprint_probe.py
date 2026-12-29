"""Closed indexed write boundary: framed digest vs versioned canonical JSON."""
import argparse,gzip,json,tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter
from ziwago.research.cam_dht_write_index import Write,owner_sha,canonical_owner_bytes,closed_write_batch,FINGERPRINT_SCHEMES
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_dht_write_index_probe import native,stress

def tuples(x):
    return tuple(tuples(v) for v in x) if type(x) is list else x

def workload(h,ops,source,repeats):
    start={s:owner_sha(h,scheme=s) for s in FINGERPRINT_SCHEMES}
    raw=canonical_owner_bytes(h)
    assert data_sha256(tuples(json.loads(raw)))==start["framed_v1"]
    initial_bytes=len(raw);del raw
    fingerprints=[]
    for rep in range(repeats):
        order=FINGERPRINT_SCHEMES if rep%2==0 else FINGERPRINT_SCHEMES[::-1]
        r={}
        for s in order:
            t=perf_counter();value=owner_sha(h,scheme=s);ms=(perf_counter()-t)*1000
            assert value==start[s];r[s]=dict(ms=ms,sha256=value)
        fingerprints.append(dict(order=list(order),receipts=r))
    memory={}
    # tracemalloc measures Python allocation peak only and is outside timing.
    if len(h.episodes_vsa) in (1024,9600):
        for s in FINGERPRINT_SCHEMES:
            tracemalloc.start()
            value=owner_sha(h,scheme=s);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            assert value==start[s];memory[s]=peak
    rows=[];queries=None
    for rep in range(repeats):
        order=FINGERPRINT_SCHEMES if rep%2==0 else FINGERPRINT_SCHEMES[::-1]
        owners={};rec={}
        for s in order:
            owners[s],rec[s]=closed_write_batch(h,ops,mode="indexed",owner_sha256=start[s],
                source_sha256=source,disposable=True,fingerprint_scheme=s)
        a,b=(owners[s] for s in FINGERPRINT_SCHEMES)
        assert a.__dict__==b.__dict__
        old=owner_sha(b);new=owner_sha(a,scheme="canonical_json_v2")
        assert old==rec["framed_v1"]["final_sha256"] and new==rec["canonical_json_v2"]["final_sha256"]
        encoded=canonical_owner_bytes(b)
        assert data_sha256(tuples(json.loads(encoded)))==old
        final_bytes=len(encoded);del encoded
        assert all(owner_sha(h,scheme=s)==start[s] for s in FINGERPRINT_SCHEMES)
        if queries is None:
            queries=[]
            selected=list(ops[::max(1,len(ops)//8)])
            oldslots=list(h.episode_slot_codes.values())
            selected.extend(Write(tuple(c),.5,.2) for c in oldslots[::max(1,len(oldslots)//8)])
            for j,op in enumerate(selected):
                options=dict(ca1_mismatch=(.05,.25,.5,.75)[j%4],top_k=3)
                x=a.retrieve_multiprobe(op.slots,**options);y=b.retrieve_multiprobe(op.slots,**options)
                p=a.ppr_associative_recall(query_slot_codes=op.slots,max_iters=3,top_k=3)
                q=b.ppr_associative_recall(query_slot_codes=op.slots,max_iters=3,top_k=3)
                assert x==y and p==q
                queries.append(dict(direct=x,graph=p,paired_receipt_sha256=data_sha256([x,p]),exact=True))
        rows.append(dict(order=list(order),receipts=rec,old_logical_final_sha256=old,new_cross_sha256=new,
            canonical_roundtrip_exact=True,canonical_final_bytes=final_bytes))
    return dict(initial_sha=start,canonical_initial_bytes=initial_bytes,fingerprints=fingerprints,python_peak_bytes=memory,
        operations_count=len(ops),repeats=rows,queries=queries,initial_restored=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=("native","stress"),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=(native if a.kind=="native" else stress)(a.seed,a.load,workload_fn=workload)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_FINGERPRINT",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    print(a.kind,a.seed,a.load,[(r["receipts"]["framed_v1"]["total_ms"],r["receipts"]["canonical_json_v2"]["total_ms"]) for r in row["repeats"]],row["python_peak_bytes"],flush=True)
if __name__=="__main__":main()
