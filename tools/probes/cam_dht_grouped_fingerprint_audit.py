"""Audit canonical stream identity, unchanged DHT results, grouped costs."""
import argparse,gzip,hashlib,json
from pathlib import Path
from statistics import median
from ziwago.organism.trainer_handoff import data_sha256

IMPLS=("buffered","streamed","streamed_grouped")
STREAMS=IMPLS[1:]
MODES=("native","csr_mixed_both")

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_DHT_GROUPED_FINGERPRINT" and not raw["G3_tested"] and not raw["release_permitted"]
    rows=[]
    for f in raw["fixtures"]:
        sha=f["initial_sha"];assert f["initial_restored"] and sha!=f["framed_initial_sha256"]
        if f["kind"]=="native_acquired_address_replay":assert f["actual_acquisition_ticks"]>0 and f["core_owner_preserved"]
        else:assert f["kind"]=="synthetic_input_native_storage_scale" and f["actual_acquisition_ticks"]==0
        assert len(f["hash_repeats"])==3
        for i,r in enumerate(f["hash_repeats"]):
            assert r["order"]==list(IMPLS if i%2==0 else IMPLS[::-1])
            assert all(x["sha256"]==sha and x["ms"]>0 for x in r["receipts"].values())
        hash_stats={m:median(r["receipts"][m]["ms"] for r in f["hash_repeats"]) for m in IMPLS}
        ratio=median(r["receipts"]["streamed"]["ms"]/r["receipts"]["streamed_grouped"]["ms"] for r in f["hash_repeats"])
        sizes=f["chunk_sizes"];assert sizes["streamed"]["bytes"]==sizes["streamed_grouped"]["bytes"]>0
        for s in sizes.values():assert s["chunks"]>0 and 0<s["max_chunk_bytes"]<=s["bytes"]
        peak=f["python_peak_bytes"]
        if f["load"] in (32,1024,9600):assert set(peak)==set(IMPLS) and min(peak.values())>0
        else:assert not peak
        assert len(f["queries"])==128 and [b["length"] for b in f["batches"]]==[1,16,128]
        full=f["batches"][-1]["reference"];batches=[]
        for b in f["batches"]:
            n=b["length"];assert b["reference"]==full[:n] and len(b["repeats"])==2
            expected=data_sha256(b["reference"])
            for i,r in enumerate(b["repeats"]):
                order=[(p,m) for m in MODES for p in STREAMS];order=order if i%2==0 else order[::-1]
                assert r["order"]==[list(x) for x in order]
                assert r["output_sha256"]=={p+"/"+m:expected for p,m in order}
                for p,m in order:
                    x=r["receipts"][p+"/"+m]
                    assert x["mode"]==m and x["owner_sha256"]==sha and x["query_pairs"]==n
                    assert x.get("fingerprint_implementation","streamed")==p
                    assert 0<x["direct_ms"] and 0<x["graph_ms"] and x["direct_ms"]+x["graph_ms"]<=x["kernel_ms"]+1e-5<=x["total_ms"]+1e-5
                for m in MODES:
                    a,c=(r["receipts"][p+"/"+m] for p in STREAMS)
                    for k in ("candidate_rows","vector_rows","csr_array_bytes","csr_episode_edges","csr_concept_edges"):
                        assert a[k]==c[k]
            stats={}
            for m in MODES:
                stats[m]={}
                for p in STREAMS:
                    stats[m][p]={k:median(r["receipts"][p+"/"+m][k] for r in b["repeats"]) for k in ("compile_ms","kernel_ms","total_ms")}
                stats[m]["total_ratio"]=median(r["receipts"]["streamed/"+m]["total_ms"]/r["receipts"]["streamed_grouped/"+m]["total_ms"] for r in b["repeats"])
                stats[m]["both_faster"]=all(r["receipts"]["streamed/"+m]["total_ms"]>r["receipts"]["streamed_grouped/"+m]["total_ms"] for r in b["repeats"])
            batches.append(dict(length=n,output_sha256=expected,stats=stats))
        mutation=None
        if f["mutation"] is not None:
            m=f["mutation"];new=m["new_sha256"];assert m["stale_pin_rejected"] and new!=sha
            expected=data_sha256(m["reference"]);assert m["output_sha256"]=={p:expected for p in STREAMS}
            for p in STREAMS:
                w,x=m["writes"][p],m["reads"][p]
                assert w["mode"]=="indexed" and w["fingerprint_implementation"]==p and w["copy_implementation"]=="data_only"
                assert w["initial_sha256"]==sha and w["final_sha256"]==new and len(w["native_write_ids"])==w["evictions"]==8
                assert w["total_ms"]>0 and x["owner_sha256"]==new and x["query_pairs"]==16 and x["mode"]=="csr_mixed_both"
                assert x.get("fingerprint_implementation","streamed")==p and x["total_ms"]>0
            assert m["writes"]["streamed"]["native_write_ids"]==m["writes"]["streamed_grouped"]["native_write_ids"]
            mutation=dict(new_sha256=new,output_sha256=expected,write_ms={p:m["writes"][p]["total_ms"] for p in STREAMS},
                          read_ms={p:m["reads"][p]["total_ms"] for p in STREAMS})
            mutation["combined_ratio"]=(mutation["write_ms"]["streamed"]+mutation["read_ms"]["streamed"])/(mutation["write_ms"]["streamed_grouped"]+mutation["read_ms"]["streamed_grouped"])
        rows.append(dict(kind=f["kind"],seed=f["seed"],load=f["load"],source_sha256=f["source_sha256"],acquisition_ticks=f["actual_acquisition_ticks"],
                         hash_ms=hash_stats,hash_ratio=ratio,chunk_sizes=sizes,python_peak_bytes=peak,batches=batches,mutation=mutation))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_DHT_GROUPED_FINGERPRINT_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["load"],r["seed"],r["hash_ms"],r["hash_ratio"],[(b["length"],round(b["stats"]["native"]["total_ratio"],3),round(b["stats"]["csr_mixed_both"]["total_ratio"],3)) for b in r["batches"]],flush=True)
if __name__=="__main__":main()
