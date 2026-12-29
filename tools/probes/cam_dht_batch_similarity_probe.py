"""Actual native DHT direct/PPR candidate score parity and scale timing."""
import argparse,gzip,json,random
from pathlib import Path
from ziwago.research.cam_dht_batch_similarity import Query,closed_query_batch,MODES
from ziwago.research.cam_dht_write_index import owner_sha
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_dht_write_index_probe import native,stress

def workload(h,ops,source,repeats,*,modes=MODES):
    start=owner_sha(h,scheme="canonical_json_v2",implementation="streamed")
    old=owner_sha(h);rng=random.Random(h.next_ep_id+1009);ids=sorted(h.episode_slot_codes)
    count=32 if len(ids)<=32 else 128
    queries=[]
    for j in range(count):
        codes=h.episode_slot_codes[ids[rng.randrange(len(ids))]]
        if j%2:
            changed=[]
            for c in codes:
                x=list(c)
                for k in rng.sample(range(4,len(x)),min(2,len(x)-4)):
                    x[k]=(x[k]+1+rng.randrange(max(1,h.block_len-1)))%h.block_len
                changed.append(tuple(x))
            codes=tuple(changed)
        queries.append(Query(tuple(codes),(.05,.25,.5,.75)[j%4],(1,3,5,8)[j%4]))
    queries=tuple(queries);rows=[];reference=None
    for rep in range(repeats):
        order=modes if rep%2==0 else modes[::-1];rec={};outputs={}
        for mode in order:
            outputs[mode],rec[mode]=closed_query_batch(h,queries,mode=mode,owner_sha256=start,
                source_sha256=source,disposable=True)
        assert all(v==outputs["native"] for v in outputs.values())
        if reference is None:reference=outputs["native"]
        else:assert reference==outputs["native"]
        assert owner_sha(h)==old and owner_sha(h,scheme="canonical_json_v2",implementation="streamed")==start
        rows.append(dict(order=list(order),receipts=rec,common_output_sha256=data_sha256(reference)))
    return dict(initial_sha=start,framed_initial_sha256=old,queries=[dict(slots=q.slots,mismatch=q.mismatch,top_k=q.top_k) for q in queries],
        reference=reference,repeats=rows,initial_restored=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=("native","stress"),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=(native if a.kind=="native" else stress)(a.seed,a.load,workload_fn=workload)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_BATCH_SIMILARITY",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    print(a.kind,a.seed,a.load,[(m,r["receipts"][m]["kernel_ms"],r["receipts"][m]["total_ms"],r["receipts"][m]["vector_rows"]) for r in row["repeats"] for m in MODES],flush=True)
if __name__=="__main__":main()
