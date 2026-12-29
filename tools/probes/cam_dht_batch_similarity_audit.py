"""Audit closed candidate scoring exact receipts and actual query parity."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
from statistics import median
from ziwago.organism.trainer_handoff import data_sha256

MODES=("native","query_local","compiled")

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_DHT_BATCH_SIMILARITY" and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["initial_sha"]!=f["framed_initial_sha256"]
        if f["kind"]=="native_acquired_address_replay":assert f["actual_acquisition_ticks"]>0 and f["core_owner_preserved"]
        else:assert f["kind"]=="synthetic_input_native_storage_scale" and f["actual_acquisition_ticks"]==0
        count=len(f["queries"]);assert count==len(f["reference"])
        expected=data_sha256(f["reference"])
        inspected=sum(x[0]["inspected_records"] for x in f["reference"])
        for q,(d,p) in zip(f["queries"],f["reference"],strict=True):
            assert len(d["top_episode_ids"])==len(d["top_scores"])==len(d["top_shard_hits"])<=q["top_k"]
            assert d["inspected_records"]>=0 and d["flat_scan_records"]==4*f["load"]
            assert len(p["ranked_episode_ids"])<=q["top_k"]
        for i,r in enumerate(f["repeats"]):
            assert r["order"]==list(MODES if i%2==0 else MODES[::-1]) and r["common_output_sha256"]==expected
            for m in MODES:
                x=r["receipts"][m];assert x["mode"]==m and x["owner_sha256"]==f["initial_sha"] and x["query_pairs"]==count
                assert 0<x["direct_ms"] and 0<x["graph_ms"] and x["direct_ms"]+x["graph_ms"]<=x["kernel_ms"]+1e-5 and x["kernel_ms"]<=x["total_ms"]
                assert x["candidate_rows"]==x["scalar_fallback_rows"]+x["vector_rows"]
                assert x["unique_vector_rows"]<=x["vector_rows"]
                if m=="native":assert x["candidate_rows"]==x["shard_batches"]==0
                else:assert x["shard_batches"]==count*8
                if m=="compiled":assert x["matrix_bytes"]>0 and x["compiled_identities"]>0
                else:assert x["matrix_bytes"]==x["compiled_identities"]==0
            a,b=(r["receipts"][m] for m in MODES[1:])
            assert a["candidate_rows"]==b["candidate_rows"] and a["shard_batches"]==b["shard_batches"]
        stats={}
        for m in MODES:
            values=[r["receipts"][m] for r in f["repeats"]]
            stats[m]={k:median(x[k] for x in values) for k in ("direct_ms","graph_ms","kernel_ms","total_ms","compile_ms")}
            for k in ("candidate_rows","vector_rows","unique_vector_rows","scalar_fallback_rows","matrix_bytes","compiled_identities"):
                assert len({x[k] for x in values})==1;stats[m][k]=values[0][k]
            for k in ("direct_ms","kernel_ms","total_ms"):
                stats[m][k+"_ratio"]=median(r["receipts"]["native"][k]/r["receipts"][m][k] for r in f["repeats"])
        output.append(dict(kind=f["kind"],seed=f["seed"],load=f["load"],source_sha256=f["source_sha256"],
            acquisition_ticks=f["actual_acquisition_ticks"],query_pairs=count,inspected_direct=inspected,output_sha256=expected,stats=stats))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_DHT_BATCH_SIMILARITY_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r,flush=True)
if __name__=="__main__":main()
