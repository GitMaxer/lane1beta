"""Actual native DHT cold/amortized crossover; fresh owner mutation rebuilds."""
import argparse,gzip,json,random
from pathlib import Path
from time import perf_counter
from ziwago.research.cam_dht_batch_similarity import Query,closed_query_batch
from ziwago.research.cam_dht_write_index import owner_sha,closed_write_batch
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_dht_write_index_probe import native,stress

MODES=("native","compiled_both","csr_both","csr_scatter_both","csr_mixed_both")
VERIFY=("csr_verify","csr_scatter_verify","csr_mixed_verify")
LENGTHS=(1,4,16,64,128)

def pin(h):
    t=perf_counter();d=owner_sha(h,scheme="canonical_json_v2",implementation="streamed")
    return d,(perf_counter()-t)*1000

def make_queries(h,count,seed,extra=()):
    rng=random.Random(seed);ids=sorted(h.episode_slot_codes);q=[]
    for j in range(count):
        codes=tuple(extra[j]) if j<len(extra) else h.episode_slot_codes[ids[rng.randrange(len(ids))]]
        if j%2:
            changed=[]
            for c in codes:
                x=list(c)
                for k in rng.sample(range(4,len(x)),min(2,len(x)-4)):
                    x[k]=(x[k]+1+rng.randrange(max(1,h.block_len-1)))%h.block_len
                changed.append(tuple(x))
            codes=tuple(changed)
        q.append(Query(tuple(codes),(.05,.25,.5,.75)[j%4],(1,3,5,8)[j%4]))
    return tuple(q)

def pack(qs):return [dict(slots=q.slots,mismatch=q.mismatch,top_k=q.top_k) for q in qs]

def run_modes(h,queries,source,sha,repeats):
    rows=[];reference=None
    for rep in range(repeats):
        order=MODES if rep%2==0 else MODES[::-1];rec={};outputs={}
        for m in order:
            out,receipt=closed_query_batch(h,queries,mode=m,owner_sha256=sha,source_sha256=source,disposable=True)
            outputs[m]=out;rec[m]=receipt
        assert all(x==outputs["native"] for x in outputs.values())
        if reference is None:reference=outputs["native"]
        else:assert reference==outputs["native"]
        assert pin(h)[0]==sha
        hsh=data_sha256(reference)
        rows.append(dict(order=list(order),receipts=rec,common_output_sha256=hsh,
                         output_sha256={k:data_sha256(v) for k,v in outputs.items()}))
    return dict(reference=reference,repeats=rows)

def workload(h,ops,source,repeats):
    sha,pin_ms=pin(h);framed=owner_sha(h);q=make_queries(h,128,1009+h.next_ep_id)
    batches=[]
    for n in LENGTHS:
        row=run_modes(h,q[:n],source,sha,repeats)
        batches.append(dict(length=n,**row))
        print("batch",len(h.episodes_vsa),n,[(m,round(row["repeats"][0]["receipts"][m]["total_ms"],2)) for m in MODES],flush=True)
    ref=batches[-1]["reference"]
    assert all(r["reference"]==ref[:r["length"]] for r in batches)
    vr={}
    # Compare exact ordered score and first-parent witness on a fixed
    # independently verified 32-query subset; timing above excludes hashing.
    for m in VERIFY:
        out,r=closed_query_batch(h,q[:32],mode=m,owner_sha256=sha,source_sha256=source,disposable=True)
        assert out==ref[:32] and r["csr_exact_checks"]==r["csr_episode_calls"]+r["csr_concept_calls"]
        vr[m]=r
    assert all(x["csr_witnesses"]==vr["csr_verify"]["csr_witnesses"] for x in vr.values())
    mutated=[]
    if len(h.episodes_vsa) in (32,1024,9600):
        current=h;current_sha=sha
        for round_id in range(2):
            newops=ops[round_id*8:round_id*8+8]
            if not newops:raise RuntimeError("Need distinct mutation operations")
            nxt,wr=closed_write_batch(current,tuple(newops),mode="indexed",owner_sha256=current_sha,source_sha256=source,
                   disposable=True,fingerprint_scheme="canonical_json_v2",fingerprint_implementation="streamed",copy_implementation="data_only")
            new_sha,new_pin=pin(nxt)
            assert new_sha==wr["final_sha256"]!=current_sha and pin(current)[0]==current_sha
            # Explicit old digest must be rejected before any query.
            try:closed_query_batch(nxt,q[:1],mode="csr_mixed_both",owner_sha256=current_sha,source_sha256=source,disposable=True)
            except ValueError as exc:
                assert "pin mismatch" in str(exc)
            else:raise RuntimeError("Stale owner pin was accepted")
            mqs=make_queries(nxt,16,1009+nxt.next_ep_id,extra=tuple(x.slots for x in newops[:4]))
            mrows=[]
            for n in (1,16):
                r=run_modes(nxt,mqs[:n],source,new_sha,1)
                mrows.append(dict(length=n,**r))
            mutated.append(dict(round=round_id,old_sha=current_sha,new_sha=new_sha,external_pin_ms=new_pin,
                   write=wr,queries=pack(mqs),stale_pin_rejected=True,batches=mrows))
            current,current_sha=nxt,new_sha
            print("mutation",len(h.episodes_vsa),round_id,round(wr["total_ms"],2),flush=True)
    assert pin(h)[0]==sha and owner_sha(h)==framed
    return dict(initial_sha=sha,framed_initial_sha256=framed,external_pin_ms=pin_ms,queries=pack(q),batches=batches,
                untimed_verify=vr,mutated=mutated,initial_restored=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=("native","stress"),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=(native if a.kind=="native" else stress)(a.seed,a.load,workload_fn=workload)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_CROSSOVER",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    print("DONE",a.kind,a.seed,a.load,flush=True)
if __name__=="__main__":main()
