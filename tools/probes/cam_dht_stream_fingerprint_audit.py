"""Audit identical SHA/byte receipts and the closed native parity experiment."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
from statistics import median
from ziwago.organism.trainer_handoff import data_sha256

IMPL=("buffered","streamed")

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_DHT_STREAM_FINGERPRINT" and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["initial_sha"]!=f["framed_initial_sha256"]
        if f["kind"]=="native_acquired_address_replay":assert f["actual_acquisition_ticks"]>0 and f["core_owner_preserved"]
        else:assert f["kind"]=="synthetic_input_native_storage_scale" and f["actual_acquisition_ticks"]==0
        def byte_receipt(x):
            assert x["exact"] and 0<x["largest_chunk"]<=x["bytes"] and x["chunks"]>=1
        byte_receipt(f["initial_bytes"])
        ratios=[];totals=[];old=set();new=set()
        for i,(p,r) in enumerate(zip(f["fingerprints"],f["repeats"],strict=True)):
            order=list(IMPL if i%2==0 else IMPL[::-1]);assert p["order"]==r["order"]==order
            a,b=(p["receipts"][m] for m in IMPL)
            assert a["sha256"]==b["sha256"]==f["initial_sha"]
            assert all(math.isfinite(x["ms"]) and x["ms"]>0 for x in (a,b));ratios.append(a["ms"]/b["ms"])
            a,b=(r["receipts"][m] for m in IMPL)
            for m,x in zip(IMPL,(a,b),strict=True):
                assert x["fingerprint_scheme"]=="canonical_json_v2" and x["fingerprint_implementation"]==m
                assert x["mode"]=="indexed" and x["initial_sha256"]==f["initial_sha"]
                assert x["allocator_checks"]==f["operations_count"]==len(x["native_write_ids"])
                assert x["allocator_global_entries"]==0 and 0<x["kernel_ms"]<=x["total_ms"]
            for k in ("native_write_ids","allocator_checks","evictions","concept_keys_reviewed","initial_links","final_links","final_sha256"):
                assert a[k]==b[k]
            byte_receipt(r["final_bytes"]);old.add(r["framed_final_sha256"]);new.add(a["final_sha256"])
            totals.append(a["total_ms"]/b["total_ms"])
        assert len(old)==len(new)==1 and old!=new
        if f["python_peak_bytes"]:assert set(f["python_peak_bytes"])==set(IMPL) and min(f["python_peak_bytes"].values())>0
        for q in f["queries"]:assert q["exact"] and data_sha256([q["direct"],q["graph"]])==q["paired_receipt_sha256"]
        output.append(dict(kind=f["kind"],seed=f["seed"],load=f["load"],source_sha256=f["source_sha256"],
            acquisition_ticks=f["actual_acquisition_ticks"],operations=f["operations_count"],query_pairs=len(f["queries"]),
            initial_bytes=f["initial_bytes"],python_peak_bytes=f["python_peak_bytes"],framed_final=next(iter(old)),json_final=next(iter(new)),
            fingerprint_ratio=median(ratios),complete_ratio=median(totals),
            buffered_fingerprint_ms=median(x["receipts"]["buffered"]["ms"] for x in f["fingerprints"]),
            streamed_fingerprint_ms=median(x["receipts"]["streamed"]["ms"] for x in f["fingerprints"]),
            buffered_total_ms=median(x["receipts"]["buffered"]["total_ms"] for x in f["repeats"]),
            streamed_total_ms=median(x["receipts"]["streamed"]["total_ms"] for x in f["repeats"])))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_DHT_STREAM_FINGERPRINT_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r,flush=True)
if __name__=="__main__":main()
