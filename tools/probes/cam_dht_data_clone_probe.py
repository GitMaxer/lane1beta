"""Actual native DHT copy isolation and complete streamed closed writes."""
import argparse,copy,gzip,json,tracemalloc
from pathlib import Path
from time import perf_counter
from ziwago.research.cam_dht_write_index import Write,owner_sha,closed_write_batch
from ziwago.research.cam_dht_data_clone import clone_native_dht,mutable_identities
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_dht_write_index_probe import native,stress

IMPLEMENTATIONS=("deepcopy","data_only")
SCHEME="canonical_json_v2"

def sha(h):
    return owner_sha(h,scheme=SCHEME,implementation="streamed")

def clone(h,impl):
    return copy.deepcopy(h) if impl=="deepcopy" else clone_native_dht(h)

def workload(h,ops,source,repeats):
    start=sha(h);old=owner_sha(h);original=mutable_identities(vars(h))
    clone_rows=[]
    for rep in range(repeats):
        order=IMPLEMENTATIONS if rep%2==0 else IMPLEMENTATIONS[::-1];r={}
        for impl in order:
            t=perf_counter();x=clone(h,impl);ms=(perf_counter()-t)*1000
            mutable=mutable_identities(vars(x))
            assert x.__dict__==h.__dict__ and sha(x)==start and not original&mutable
            assert len(mutable)==len(original)
            r[impl]=dict(ms=ms,sha256=start,mutable_containers=len(mutable),shared_mutable=len(mutable&original))
            del x
        clone_rows.append(dict(order=list(order),receipts=r))
    memory={}
    if len(h.episodes_vsa) in (1024,9600):
        for impl in IMPLEMENTATIONS:
            tracemalloc.start();x=clone(h,impl);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            assert sha(x)==start;memory[impl]=peak;del x
    rows=[];queries=None
    for rep in range(repeats):
        order=IMPLEMENTATIONS if rep%2==0 else IMPLEMENTATIONS[::-1];owners={};rec={}
        for impl in order:
            owners[impl],rec[impl]=closed_write_batch(h,ops,mode="indexed",owner_sha256=start,
                source_sha256=source,disposable=True,fingerprint_scheme=SCHEME,fingerprint_implementation="streamed",copy_implementation=impl)
        a,b=(owners[s] for s in IMPLEMENTATIONS)
        assert a.__dict__==b.__dict__ and rec["deepcopy"]["final_sha256"]==rec["data_only"]["final_sha256"]
        old_final=owner_sha(a);assert owner_sha(b)==old_final
        ma,mb=(mutable_identities(vars(x)) for x in (a,b))
        assert not ma&mb and not original&ma and not original&mb
        assert len(ma)==len(mb) and sha(h)==start and owner_sha(h)==old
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
        rows.append(dict(order=list(order),receipts=rec,framed_final_sha256=old_final,
            mutable_containers=len(ma),shared_mutable=0))
    return dict(initial_sha=start,framed_initial_sha256=old,initial_mutable_containers=len(original),
        clone_rows=clone_rows,python_peak_bytes=memory,operations_count=len(ops),repeats=rows,queries=queries,initial_restored=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=("native","stress"),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=(native if a.kind=="native" else stress)(a.seed,a.load,workload_fn=workload)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_DATA_CLONE",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    print(a.kind,a.seed,a.load,[(r["receipts"]["deepcopy"]["copy_ms"],r["receipts"]["data_only"]["copy_ms"],r["receipts"]["deepcopy"]["total_ms"],r["receipts"]["data_only"]["total_ms"]) for r in row["repeats"]],row["python_peak_bytes"],flush=True)
if __name__=="__main__":main()
