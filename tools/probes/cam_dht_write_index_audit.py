"""Independent allocator/posting accounting from actual bounded write inputs."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
from statistics import median
from ziwago.organism.trainer_handoff import data_sha256


def reconstruct(f):
    b=f["base"];resident=set(b["resident"]);cap=b["capacity"];nxt=b["next_id"]
    forward={int(i):list(v) for i,v in b["forward"].items()}
    reverse={k:list(v) for k,v in b["reverse"].items()}
    initial=sum(map(len,reverse.values()));counts=dict(allocator_checks=0,allocator_global_entries=0,evictions=0,
        native_concept_keys=0,indexed_concept_keys=0);ids=[]
    def evict(i):
        assert i in resident;resident.remove(i);counts["evictions"]+=1
        counts["native_concept_keys"]+=len(reverse)
        counts["indexed_concept_keys"]+=len(set(forward.pop(i,())))
        for c in list(reverse):
            after=[j for j in reverse[c] if j!=i]
            if after:reverse[c]=after
            else:del reverse[c]
    for op in f["operations"]:
        assert nxt not in resident and (not resident or nxt>max(resident))
        counts["allocator_checks"]+=1;counts["allocator_global_entries"]+=len(resident)
        while len(resident)>cap:evict(min(resident))
        if len(resident)==cap:evict(nxt-cap if nxt-cap in resident else min(resident))
        resident.add(nxt);ids.append(nxt)
        concepts=op["concepts"]
        if concepts:
            forward[nxt]=list(concepts)
            for c in concepts:reverse.setdefault(c,[]).append(nxt)
        nxt+=1
    return dict(**counts,native_write_ids=ids,initial_links=initial,final_links=sum(map(len,reverse.values())))


def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_CLOSED_DHT_WRITE_INDEX" and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["load"]==len(f["base"]["resident"])
        if f["kind"]=="native_acquired_address_replay":assert f["actual_acquisition_ticks"]>0 and f["core_owner_preserved"]
        else:assert f["kind"]=="synthetic_input_native_storage_scale" and f["actual_acquisition_ticks"]==0
        expected=reconstruct(f);hashes=set();initial=set();ratios=[];totals=[]
        for i,r in enumerate(f["repeats"]):
            assert r["order"]==(["native","indexed"] if i%2==0 else ["indexed","native"])
            n,x=(r["receipts"][m] for m in ("native","indexed"))
            for a in n,x:
                for k in ("native_write_ids","initial_links","final_links","allocator_checks","evictions"):
                    assert a[k]==expected[k]
                assert math.isfinite(a["kernel_ms"]) and 0<a["kernel_ms"]<=a["total_ms"]
                hashes.add(a["final_sha256"]);initial.add(a["initial_sha256"])
            assert n["allocator_global_entries"]==expected["allocator_global_entries"] and x["allocator_global_entries"]==0
            assert n["concept_keys_reviewed"]==expected["native_concept_keys"] and x["concept_keys_reviewed"]==expected["indexed_concept_keys"]
            ratios.append(n["kernel_ms"]/x["kernel_ms"]);totals.append(n["total_ms"]/x["total_ms"])
        assert len(hashes)==len(initial)==1
        for q in f["queries"]:assert q["exact"] and data_sha256([q["direct"],q["graph"]])==q["paired_receipt_sha256"]
        output.append(dict(kind=f["kind"],seed=f["seed"],load=f["load"],source_sha256=f["source_sha256"],actual_acquisition_ticks=f["actual_acquisition_ticks"],
            expected=expected,initial_sha256=next(iter(initial)),final_sha256=next(iter(hashes)),matched_query_pairs=len(f["queries"]),
            median_kernel_ratio=median(ratios),median_total_ratio=median(totals),
            native_kernel_ms=median(r["receipts"]["native"]["kernel_ms"] for r in f["repeats"]),
            indexed_kernel_ms=median(r["receipts"]["indexed"]["kernel_ms"] for r in f["repeats"]),
            native_total_ms=median(r["receipts"]["native"]["total_ms"] for r in f["repeats"]),
            indexed_total_ms=median(r["receipts"]["indexed"]["total_ms"] for r in f["repeats"])))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_CLOSED_DHT_WRITE_INDEX_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["kind"],r["seed"],r["load"],r["expected"],r["median_kernel_ratio"],r["median_total_ratio"],flush=True)
if __name__=="__main__":main()
