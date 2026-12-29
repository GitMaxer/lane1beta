"""Actual byte-equivalent streaming canonical v2 DHT fingerprint."""
import argparse,gzip,json,tracemalloc
from pathlib import Path
from time import perf_counter
from ziwago.research.cam_dht_write_index import Write,owner_sha,canonical_owner_bytes,closed_write_batch
from ziwago.research.cam_dht_stream_fingerprint import iter_canonical_owner_chunks
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_dht_write_index_probe import native,stress

IMPLEMENTATIONS=("buffered","streamed")
SCHEME="canonical_json_v2"

def sha(h,implementation):
    return owner_sha(h,scheme=SCHEME,implementation=implementation)

def byte_check(h):
    reference=canonical_owner_bytes(h);offset=0;largest=0;n=0
    for part in iter_canonical_owner_chunks(h):
        assert part==reference[offset:offset+len(part)]
        offset+=len(part);largest=max(largest,len(part));n+=1
    assert offset==len(reference)
    return dict(bytes=offset,largest_chunk=largest,chunks=n,exact=True)

def workload(h,ops,source,repeats):
    start=sha(h,"buffered");assert sha(h,"streamed")==start;old=owner_sha(h)
    initial_bytes=byte_check(h)
    fingerprints=[]
    for rep in range(repeats):
        order=IMPLEMENTATIONS if rep%2==0 else IMPLEMENTATIONS[::-1];r={}
        for impl in order:
            t=perf_counter();value=sha(h,impl);ms=(perf_counter()-t)*1000
            assert value==start;r[impl]=dict(ms=ms,sha256=value)
        fingerprints.append(dict(order=list(order),receipts=r))
    memory={}
    if len(h.episodes_vsa) in (1024,9600):
        for impl in IMPLEMENTATIONS:
            tracemalloc.start();value=sha(h,impl);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            assert value==start;memory[impl]=peak
    rows=[];queries=None
    for rep in range(repeats):
        order=IMPLEMENTATIONS if rep%2==0 else IMPLEMENTATIONS[::-1];owners={};rec={}
        for impl in order:
            owners[impl],rec[impl]=closed_write_batch(h,ops,mode="indexed",owner_sha256=start,
                source_sha256=source,disposable=True,fingerprint_scheme=SCHEME,fingerprint_implementation=impl)
        a,b=(owners[s] for s in IMPLEMENTATIONS)
        assert a.__dict__==b.__dict__ and rec["buffered"]["final_sha256"]==rec["streamed"]["final_sha256"]
        old_final=owner_sha(a);assert owner_sha(b)==old_final
        final=byte_check(b);assert sha(a,"streamed")==rec["buffered"]["final_sha256"]
        assert owner_sha(h)==old and sha(h,"buffered")==sha(h,"streamed")==start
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
        rows.append(dict(order=list(order),receipts=rec,framed_final_sha256=old_final,final_bytes=final))
    return dict(initial_sha=start,framed_initial_sha256=old,initial_bytes=initial_bytes,fingerprints=fingerprints,python_peak_bytes=memory,
        operations_count=len(ops),repeats=rows,queries=queries,initial_restored=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=("native","stress"),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=(native if a.kind=="native" else stress)(a.seed,a.load,workload_fn=workload)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_STREAM_FINGERPRINT",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    print(a.kind,a.seed,a.load,[(r["receipts"]["buffered"]["total_ms"],r["receipts"]["streamed"]["total_ms"]) for r in row["repeats"]],row["python_peak_bytes"],row["initial_bytes"],flush=True)
if __name__=="__main__":main()
