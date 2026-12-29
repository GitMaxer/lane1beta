"""Audit explicitly versioned owner fingerprints and real native closed outputs."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
from statistics import median
from ziwago.organism.trainer_handoff import data_sha256

SCHEMES=("framed_v1","canonical_json_v2")

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_DHT_FINGERPRINT" and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["canonical_initial_bytes"]>0
        if f["kind"]=="native_acquired_address_replay":assert f["actual_acquisition_ticks"]>0 and f["core_owner_preserved"]
        else:assert f["kind"]=="synthetic_input_native_storage_scale" and f["actual_acquisition_ticks"]==0
        initial=f["initial_sha"];assert set(initial)==set(SCHEMES) and len(set(initial.values()))==2
        old=set();new=set();fr=[];total=[];kernel=[]
        for i,(p,r) in enumerate(zip(f["fingerprints"],f["repeats"],strict=True)):
            order=list(SCHEMES if i%2==0 else SCHEMES[::-1]);assert p["order"]==r["order"]==order
            a,b=(p["receipts"][s] for s in SCHEMES)
            assert a["sha256"]==initial[SCHEMES[0]] and b["sha256"]==initial[SCHEMES[1]]
            assert all(math.isfinite(x["ms"]) and x["ms"]>0 for x in (a,b));fr.append(a["ms"]/b["ms"])
            a,b=(r["receipts"][s] for s in SCHEMES)
            for s,x in zip(SCHEMES,(a,b),strict=True):
                assert x["fingerprint_scheme"]==s and x["mode"]=="indexed" and x["initial_sha256"]==initial[s]
                assert x["allocator_checks"]==f["operations_count"]==len(x["native_write_ids"])
                assert x["allocator_global_entries"]==0 and 0<x["kernel_ms"]<=x["total_ms"]
            for k in ("native_write_ids","allocator_checks","evictions","concept_keys_reviewed","initial_links","final_links"):
                assert a[k]==b[k]
            assert a["final_sha256"]==r["old_logical_final_sha256"] and b["final_sha256"]==r["new_cross_sha256"]
            assert r["canonical_roundtrip_exact"] and r["canonical_final_bytes"]>0
            old.add(a["final_sha256"]);new.add(b["final_sha256"])
            total.append(a["total_ms"]/b["total_ms"]);kernel.append(a["kernel_ms"]/b["kernel_ms"])
        assert len(old)==len(new)==1 and old!=new
        for q in f["queries"]:assert q["exact"] and data_sha256([q["direct"],q["graph"]])==q["paired_receipt_sha256"]
        if f["python_peak_bytes"]:assert set(f["python_peak_bytes"])==set(SCHEMES) and min(f["python_peak_bytes"].values())>0
        output.append(dict(kind=f["kind"],seed=f["seed"],load=f["load"],source_sha256=f["source_sha256"],
            acquisition_ticks=f["actual_acquisition_ticks"],operations=f["operations_count"],query_pairs=len(f["queries"]),
            canonical_initial_bytes=f["canonical_initial_bytes"],python_peak_bytes=f["python_peak_bytes"],
            framed_final=next(iter(old)),json_final=next(iter(new)),
            fingerprint_ratio=median(fr),complete_ratio=median(total),kernel_ratio=median(kernel),
            framed_fingerprint_ms=median(x["receipts"][SCHEMES[0]]["ms"] for x in f["fingerprints"]),
            json_fingerprint_ms=median(x["receipts"][SCHEMES[1]]["ms"] for x in f["fingerprints"]),
            framed_total_ms=median(x["receipts"][SCHEMES[0]]["total_ms"] for x in f["repeats"]),
            json_total_ms=median(x["receipts"][SCHEMES[1]]["total_ms"] for x in f["repeats"])))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_DHT_FINGERPRINT_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r,flush=True)
if __name__=="__main__":main()
