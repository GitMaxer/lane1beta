"""Audit exact data-only clone ownership and native closed batch receipts."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
from statistics import median
from ziwago.organism.trainer_handoff import data_sha256

IMPL=("deepcopy","data_only")

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_DHT_DATA_CLONE" and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["initial_sha"]!=f["framed_initial_sha256"]
        if f["kind"]=="native_acquired_address_replay":assert f["actual_acquisition_ticks"]>0 and f["core_owner_preserved"]
        else:assert f["kind"]=="synthetic_input_native_storage_scale" and f["actual_acquisition_ticks"]==0
        ratios=[];totals=[];old=set();new=set()
        for i,(p,r) in enumerate(zip(f["clone_rows"],f["repeats"],strict=True)):
            order=list(IMPL if i%2==0 else IMPL[::-1]);assert p["order"]==r["order"]==order
            a,b=(p["receipts"][m] for m in IMPL)
            for x in (a,b):
                assert x["sha256"]==f["initial_sha"] and x["mutable_containers"]==f["initial_mutable_containers"] and x["shared_mutable"]==0
                assert math.isfinite(x["ms"]) and x["ms"]>0
            ratios.append(a["ms"]/b["ms"])
            a,b=(r["receipts"][m] for m in IMPL)
            for m,x in zip(IMPL,(a,b),strict=True):
                assert x["fingerprint_scheme"]=="canonical_json_v2" and x["fingerprint_implementation"]=="streamed" and x["copy_implementation"]==m
                assert x["mode"]=="indexed" and x["initial_sha256"]==f["initial_sha"]
                assert x["allocator_checks"]==f["operations_count"]==len(x["native_write_ids"])
                assert x["allocator_global_entries"]==0 and 0<x["kernel_ms"]<=x["total_ms"] and 0<x["copy_ms"]<=x["total_ms"]
            for k in ("native_write_ids","allocator_checks","evictions","concept_keys_reviewed","initial_links","final_links","final_sha256"):
                assert a[k]==b[k]
            assert r["mutable_containers"]>0 and r["shared_mutable"]==0
            old.add(r["framed_final_sha256"]);new.add(a["final_sha256"])
            totals.append(a["total_ms"]/b["total_ms"])
        assert len(old)==len(new)==1 and old!=new
        if f["python_peak_bytes"]:assert set(f["python_peak_bytes"])==set(IMPL) and min(f["python_peak_bytes"].values())>0
        for q in f["queries"]:assert q["exact"] and data_sha256([q["direct"],q["graph"]])==q["paired_receipt_sha256"]
        output.append(dict(kind=f["kind"],seed=f["seed"],load=f["load"],source_sha256=f["source_sha256"],
            acquisition_ticks=f["actual_acquisition_ticks"],operations=f["operations_count"],query_pairs=len(f["queries"]),
            initial_mutable_containers=f["initial_mutable_containers"],python_peak_bytes=f["python_peak_bytes"],
            framed_final=next(iter(old)),json_final=next(iter(new)),clone_ratio=median(ratios),complete_ratio=median(totals),
            deepcopy_ms=median(x["receipts"]["deepcopy"]["ms"] for x in f["clone_rows"]),
            data_only_ms=median(x["receipts"]["data_only"]["ms"] for x in f["clone_rows"]),
            deepcopy_total_ms=median(x["receipts"]["deepcopy"]["total_ms"] for x in f["repeats"]),
            data_only_total_ms=median(x["receipts"]["data_only"]["total_ms"] for x in f["repeats"])))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_DHT_DATA_CLONE_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r,flush=True)
if __name__=="__main__":main()
