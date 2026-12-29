"""Fresh native owner exact grouped fingerprint and closure timing."""
import argparse,gzip,json,tracemalloc
from pathlib import Path
from time import perf_counter
from ziwago.research.cam_dht_write_index import owner_sha,closed_write_batch,canonical_owner_bytes
from ziwago.research.cam_dht_batch_similarity import closed_query_batch
from ziwago.research.cam_dht_grouped_fingerprint import iter_grouped_owner_chunks
from ziwago.research.cam_dht_stream_fingerprint import iter_canonical_owner_chunks
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_dht_crossover_probe import make_queries,pack
from tools.probes.cam_dht_write_index_probe import native,stress

IMPLS=("buffered","streamed","streamed_grouped")
STREAMS=IMPLS[1:]
MODES=("native","csr_mixed_both")

def sha(h,impl):return owner_sha(h,scheme="canonical_json_v2",implementation=impl)
def pin(h,impl):
    t=perf_counter();x=sha(h,impl);return x,(perf_counter()-t)*1000

def workload(h,ops,source,repeats):
    baseline=sha(h,"buffered");framed=owner_sha(h)
    assert all(sha(h,m)==baseline for m in IMPLS)
    rows=[]
    for rep in range(3):
        order=IMPLS if rep%2==0 else IMPLS[::-1];p={}
        for m in order:
            d,ms=pin(h,m);assert d==baseline;p[m]=dict(sha256=d,ms=ms)
        rows.append(dict(order=list(order),receipts=p))
    sizes={}
    for m,func in (("streamed",iter_canonical_owner_chunks),("streamed_grouped",iter_grouped_owner_chunks)):
        count=total=peak=0
        for part in func(h):count+=1;total+=len(part);peak=max(peak,len(part))
        sizes[m]=dict(chunks=count,bytes=total,max_chunk_bytes=peak)
    assert sizes["streamed"]["bytes"]==sizes["streamed_grouped"]["bytes"]
    if len(h.episodes_vsa)<=32:
        exact=canonical_owner_bytes(h)
        for limit in (64,257,8192):assert b"".join(iter_grouped_owner_chunks(h,max_nodes=limit))==exact
    peak={}
    if len(h.episodes_vsa) in (32,1024,9600):
        for m in IMPLS:
            tracemalloc.start();d=sha(h,m);_,p=tracemalloc.get_traced_memory();tracemalloc.stop()
            assert d==baseline;peak[m]=p
    print("fingerprint",len(h.episodes_vsa),[(m,[round(r["receipts"][m]["ms"],3) for r in rows]) for m in IMPLS],sizes,peak,flush=True)
    q=make_queries(h,128,1009+h.next_ep_id)
    batches=[];ref_full=None
    for n in (1,16,128):
        modes=tuple((p,m) for m in MODES for p in STREAMS)
        paired=[];ref=None
        for rep in range(repeats):
            order=modes if rep%2==0 else modes[::-1];receipts={};outputs={}
            for impl,mode in order:
                x,r=closed_query_batch(h,q[:n],mode=mode,owner_sha256=baseline,source_sha256=source,
                                      disposable=True,fingerprint_implementation=impl)
                key=impl+"/"+mode;outputs[key]=x;receipts[key]=r
            if ref is None:ref=outputs["streamed/native"]
            assert all(x==ref for x in outputs.values())
            paired.append(dict(order=[list(x) for x in order],receipts=receipts,
                               output_sha256={k:data_sha256(v) for k,v in outputs.items()}))
        batches.append(dict(length=n,reference=ref,repeats=paired))
    assert all(b["reference"]==batches[-1]["reference"][:b["length"]] for b in batches)
    mutation=None
    if len(h.episodes_vsa) in (32,1024,9600):
        # Same actual 8 operations from the same exact owner. Do not retain
        # measurement from either copy outside its independent receipt.
        nops=ops[:8];copies={};receipts={}
        for impl in STREAMS:
            a,r=closed_write_batch(h,nops,mode="indexed",owner_sha256=baseline,source_sha256=source,disposable=True,
                                   fingerprint_scheme="canonical_json_v2",fingerprint_implementation=impl,copy_implementation="data_only")
            copies[impl]=a;receipts[impl]=r
        a,b=(copies[m] for m in STREAMS);new=receipts["streamed"]["final_sha256"]
        assert a.__dict__==b.__dict__ and new==receipts["streamed_grouped"]["final_sha256"]!=baseline
        assert all(sha(b,m)==new for m in IMPLS)
        try:closed_query_batch(b,q[:1],mode="native",owner_sha256=baseline,source_sha256=source,disposable=True,fingerprint_implementation="streamed_grouped")
        except ValueError as exc:assert "pin mismatch" in str(exc)
        else:raise RuntimeError("Stale pin accepted")
        mq=make_queries(b,16,1019+b.next_ep_id,extra=tuple(x.slots for x in nops[:4]))
        outputs={};reads={}
        for impl in STREAMS:
            x,r=closed_query_batch(copies[impl],mq,mode="csr_mixed_both",owner_sha256=new,source_sha256=source,disposable=True,fingerprint_implementation=impl)
            outputs[impl]=x;reads[impl]=r
        assert outputs["streamed"]==outputs["streamed_grouped"]
        mutation=dict(writes=receipts,reads=reads,reference=outputs["streamed"],queries=pack(mq),new_sha256=new,
                        output_sha256={k:data_sha256(x) for k,x in outputs.items()},stale_pin_rejected=True)
    assert all(sha(h,m)==baseline for m in IMPLS) and owner_sha(h)==framed
    return dict(initial_sha=baseline,framed_initial_sha256=framed,initial_restored=True,hash_repeats=rows,chunk_sizes=sizes,
                python_peak_bytes=peak,queries=pack(q),batches=batches,mutation=mutation)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=("native","stress"),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=(native if a.kind=="native" else stress)(a.seed,a.load,workload_fn=workload)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_GROUPED_FINGERPRINT",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    print("DONE",a.kind,a.seed,a.load,flush=True)
if __name__=="__main__":main()
