"""Audit exact ordered raw CSR witnesses and full native query parity."""
import argparse,gzip,hashlib,json
from pathlib import Path
from statistics import median
from ziwago.organism.trainer_handoff import data_sha256

MODES=("native","compiled_both","csr","csr_both")

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_DHT_CSR_PPR" and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["initial_sha"]!=f["framed_initial_sha256"]
        if f["kind"]=="native_acquired_address_replay":assert f["actual_acquisition_ticks"]>0 and f["core_owner_preserved"]
        else:assert f["kind"]=="synthetic_input_native_storage_scale" and f["actual_acquisition_ticks"]==0
        count=len(f["queries"]);assert count==len(f["reference"])
        expected=data_sha256(f["reference"]);v=f["untimed_verify"]
        assert v["mode"]=="csr_verify" and v["query_pairs"]==count and v["owner_sha256"]==f["initial_sha"]
        w=v["csr_witnesses"]
        assert len(w)==v["csr_exact_checks"]==v["csr_episode_calls"]+v["csr_concept_calls"]>0
        for x in w:assert x["actual_sha256"]==x["reference_sha256"] and len(x["actual_sha256"])==64
        for k in ("episode","concept"):
            assert sum(x["kind"]==k for x in w)==v["csr_"+k+"_calls"]
            assert sum(x["edges"] for x in w if x["kind"]==k)==v["csr_"+k+"_edges"]
        for i,r in enumerate(f["repeats"]):
            assert r["order"]==list(MODES if i%2==0 else MODES[::-1]) and r["common_output_sha256"]==expected
            for m in MODES:
                x=r["receipts"][m];assert x["mode"]==m and x["owner_sha256"]==f["initial_sha"] and x["query_pairs"]==count
                assert 0<x["direct_ms"] and 0<x["graph_ms"] and x["direct_ms"]+x["graph_ms"]<=x["kernel_ms"]+1e-5 and x["kernel_ms"]<=x["total_ms"]
                assert x["csr_exact_checks"]==0 and not x["csr_witnesses"]
                if m in ("csr","csr_both"):
                    assert x["csr_array_bytes"]==v["csr_array_bytes"]>0 and x["ppr_cache_bytes"]==0
                    for k in ("episode","concept"):
                        assert x["csr_"+k+"_calls"]==v["csr_"+k+"_calls"]
                        assert x["csr_"+k+"_edges"]==v["csr_"+k+"_edges"]
                else:
                    assert x["csr_array_bytes"]==0 and x["csr_episode_calls"]==x["csr_concept_calls"]==0
                    for k in ("episode","concept"):assert x[k+"_calls"]==v["csr_"+k+"_calls"]
                if m in ("compiled_both","csr_both"):assert x["matrix_bytes"]>0
                else:assert x["matrix_bytes"]==0
            assert r["receipts"]["compiled_both"]["ppr_cache_bytes"]>0
        stats={}
        for m in MODES:
            values=[r["receipts"][m] for r in f["repeats"]]
            stats[m]={k:median(x[k] for x in values) for k in ("direct_ms","graph_ms","kernel_ms","total_ms","compile_ms")}
            for k in ("candidate_rows","vector_rows","matrix_bytes","ppr_cache_bytes","csr_array_bytes","csr_episode_calls","csr_concept_calls","csr_episode_edges","csr_concept_edges"):
                assert len({x[k] for x in values})==1;stats[m][k]=values[0][k]
            for k in ("graph_ms","kernel_ms","total_ms"):
                stats[m][k+"_ratio"]=median(r["receipts"]["native"][k]/r["receipts"][m][k] for r in f["repeats"])
        output.append(dict(kind=f["kind"],seed=f["seed"],load=f["load"],source_sha256=f["source_sha256"],
            acquisition_ticks=f["actual_acquisition_ticks"],query_pairs=count,output_sha256=expected,
            raw_exact_checks=len(w),verified_episode_edges=v["csr_episode_edges"],verified_concept_edges=v["csr_concept_edges"],stats=stats))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_DHT_CSR_PPR_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r,flush=True)
if __name__=="__main__":main()
