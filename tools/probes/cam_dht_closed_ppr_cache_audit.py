"""Audit exact native closed PPR cache and candidate scoring factorial."""
import argparse,gzip,hashlib,json
from pathlib import Path
from statistics import median
from ziwago.organism.trainer_handoff import data_sha256

MODES=("native","compiled","ppr_cache","compiled_both")

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_DHT_CLOSED_PPR_CACHE" and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["initial_sha"]!=f["framed_initial_sha256"]
        if f["kind"]=="native_acquired_address_replay":assert f["actual_acquisition_ticks"]>0 and f["core_owner_preserved"]
        else:assert f["kind"]=="synthetic_input_native_storage_scale" and f["actual_acquisition_ticks"]==0
        count=len(f["queries"]);assert count==len(f["reference"])
        expected=data_sha256(f["reference"])
        for i,r in enumerate(f["repeats"]):
            assert r["order"]==list(MODES if i%2==0 else MODES[::-1]) and r["common_output_sha256"]==expected
            for m in MODES:
                x=r["receipts"][m];assert x["mode"]==m and x["owner_sha256"]==f["initial_sha"] and x["query_pairs"]==count
                assert 0<x["direct_ms"] and 0<x["graph_ms"] and x["direct_ms"]+x["graph_ms"]<=x["kernel_ms"]+1e-5 and x["kernel_ms"]<=x["total_ms"]
                assert x["candidate_rows"]==x["scalar_fallback_rows"]+x["vector_rows"]
                if m in ("compiled","compiled_both"):assert x["matrix_bytes"]>0 and x["compiled_identities"]>0
                else:assert x["matrix_bytes"]==x["compiled_identities"]==x["candidate_rows"]==0
                if m in ("ppr_cache","compiled_both"):
                    assert x["ppr_cache_bytes"]>0
                    for k in ("episode","concept"):assert x[k+"_new_rows"]==x[k+"_peak_rows"]
                else:assert x["ppr_cache_bytes"]==0
            n,c,p,b=(r["receipts"][m] for m in MODES)
            for k in ("episode","concept"):
                assert n[k+"_calls"]==c[k+"_calls"]==p[k+"_calls"]==b[k+"_calls"]
                assert n[k+"_new_rows"]==c[k+"_new_rows"]>=p[k+"_new_rows"]==b[k+"_new_rows"]
            assert c["candidate_rows"]==b["candidate_rows"] and c["vector_rows"]==b["vector_rows"]
        stats={}
        for m in MODES:
            values=[r["receipts"][m] for r in f["repeats"]]
            stats[m]={k:median(x[k] for x in values) for k in ("direct_ms","graph_ms","kernel_ms","total_ms","compile_ms")}
            for k in ("candidate_rows","vector_rows","matrix_bytes","compiled_identities","ppr_cache_bytes","episode_new_rows","concept_new_rows","episode_calls","concept_calls","episode_peak_rows","concept_peak_rows"):
                assert len({x[k] for x in values})==1;stats[m][k]=values[0][k]
            for k in ("graph_ms","kernel_ms","total_ms"):
                stats[m][k+"_ratio"]=median(r["receipts"]["native"][k]/r["receipts"][m][k] for r in f["repeats"])
        output.append(dict(kind=f["kind"],seed=f["seed"],load=f["load"],source_sha256=f["source_sha256"],
            acquisition_ticks=f["actual_acquisition_ticks"],query_pairs=count,output_sha256=expected,stats=stats))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_DHT_CLOSED_PPR_CACHE_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r,flush=True)
if __name__=="__main__":main()
