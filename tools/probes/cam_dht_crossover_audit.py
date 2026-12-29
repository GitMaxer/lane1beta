"""Audit closed DHT crossover, mixed raw parity, mutated owner pin and costs."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
from statistics import median
from ziwago.organism.trainer_handoff import data_sha256

MODES=("native","compiled_both","csr_both","csr_scatter_both","csr_mixed_both")
VERIFY=("csr_verify","csr_scatter_verify","csr_mixed_verify")
LENGTHS=(1,4,16,64,128)

def batch(b,sha,queries,load,pin,write_ms=0.):
    n=b["length"];ref=b["reference"];assert len(ref)==n
    expected=data_sha256(ref)
    for q,(d,p) in zip(queries[:n],ref,strict=True):
        assert len(d["top_episode_ids"])==len(d["top_scores"])==len(d["top_shard_hits"])<=q["top_k"]
        assert d["inspected_records"]>=0 and d["flat_scan_records"]==4*load
        assert len(p["ranked_episode_ids"])<=q["top_k"]
    stats={}
    for i,r in enumerate(b["repeats"]):
        assert r["order"]==list(MODES if i%2==0 else MODES[::-1])
        assert r["common_output_sha256"]==expected and r["output_sha256"]=={m:expected for m in MODES}
        for m in MODES:
            x=r["receipts"][m];assert x["mode"]==m and x["owner_sha256"]==sha and x["query_pairs"]==n
            assert 0<x["direct_ms"] and 0<x["graph_ms"] and x["direct_ms"]+x["graph_ms"]<=x["kernel_ms"]+1e-5
            assert x["kernel_ms"]<=x["total_ms"] and 0<=x["compile_ms"]<=x["total_ms"]
            assert x["candidate_rows"]==x["scalar_fallback_rows"]+x["vector_rows"]
            assert x["unique_vector_rows"]<=x["vector_rows"] and not x["csr_witnesses"] and x["csr_exact_checks"]==0
            if m=="native":assert x["csr_array_bytes"]==x["matrix_bytes"]==x["candidate_rows"]==0
            else:
                assert x["matrix_bytes"]>0 and x["compiled_identities"]>0 and x["shard_batches"]==n*8
                if m=="compiled_both":assert x["ppr_cache_bytes"]>0 and x["csr_array_bytes"]==0
                else:
                    assert x["csr_array_bytes"]>0 and 0<x["csr_propagation_ms"]<=x["graph_ms"]
                    assert x["csr_episode_calls"]==n and x["csr_concept_calls"]<=n
            if m=="csr_mixed_both":assert x["csr_strategy_by_kind"]=={"episode":"first_scatter","concept":"first_sort"}
        c=[r["receipts"][m] for m in MODES[1:]]
        assert len({x["candidate_rows"] for x in c})==1
        g=c[1:];assert all(x["csr_episode_edges"]==g[0]["csr_episode_edges"] and x["csr_concept_edges"]==g[0]["csr_concept_edges"] for x in g)
    for m in MODES:
        rec=[r["receipts"][m] for r in b["repeats"]]
        stats[m]={k:median(x[k] for x in rec) for k in ("direct_ms","graph_ms","kernel_ms","total_ms","compile_ms","csr_propagation_ms")}
        for k in ("matrix_bytes","csr_array_bytes","csr_episode_edges","csr_concept_edges","candidate_rows","vector_rows"):
            assert len({x[k] for x in rec})==1;stats[m][k]=rec[0][k]
        stats[m]["external_pin_plus_total_ms"]=stats[m]["total_ms"]+pin
        stats[m]["write_pin_query_ms"]=stats[m]["total_ms"]+pin+write_ms
        stats[m]["closure_ratio"]=median(r["receipts"]["native"]["total_ms"]/r["receipts"][m]["total_ms"] for r in b["repeats"])
        stats[m]["with_external_pin_ratio"]=median((r["receipts"]["native"]["total_ms"]+pin)/(r["receipts"][m]["total_ms"]+pin) for r in b["repeats"])
        stats[m]["write_pin_query_ratio"]=median((r["receipts"]["native"]["total_ms"]+pin+write_ms)/(r["receipts"][m]["total_ms"]+pin+write_ms) for r in b["repeats"])
    fastest=min(MODES,key=lambda m:stats[m]["total_ms"])
    return dict(length=n,output_sha256=expected,fastest_median=fastest,stats=stats)

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_DHT_CROSSOVER" and not raw["G3_tested"] and not raw["release_permitted"]
    rows=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["initial_sha"]!=f["framed_initial_sha256"] and f["external_pin_ms"]>0
        if f["kind"]=="native_acquired_address_replay":assert f["actual_acquisition_ticks"]>0 and f["core_owner_preserved"]
        else:assert f["kind"]=="synthetic_input_native_storage_scale" and f["actual_acquisition_ticks"]==0
        assert [x["length"] for x in f["batches"]]==list(LENGTHS) and len(f["queries"])==128
        full=f["batches"][-1]["reference"]
        for b in f["batches"]:
            assert b["reference"]==full[:b["length"]] and len(b["repeats"])==2
        stats=[batch(b,f["initial_sha"],f["queries"],f["load"],f["external_pin_ms"]) for b in f["batches"]]
        vr=f["untimed_verify"];w=vr["csr_verify"]["csr_witnesses"]
        for m in VERIFY:
            x=vr[m];assert x["mode"]==m and x["query_pairs"]==32 and x["owner_sha256"]==f["initial_sha"]
            assert x["csr_witnesses"]==w and len(w)==x["csr_exact_checks"]==x["csr_episode_calls"]+x["csr_concept_calls"]>0
            for k in ("episode","concept"):
                assert sum(z["edges"] for z in w if z["kind"]==k)==x["csr_"+k+"_edges"]
                assert sum(z["kind"]==k for z in w)==x["csr_"+k+"_calls"]
        assert vr["csr_mixed_verify"]["csr_strategy_by_kind"]=={"episode":"first_scatter","concept":"first_sort"}
        for r in w:assert r["actual_sha256"]==r["reference_sha256"] and len(r["actual_sha256"])==64
        mutated=[];sha=f["initial_sha"];prior_ids=None
        assert len(f["mutated"])==(2 if f["load"] in (32,1024,9600) else 0)
        for i,m in enumerate(f["mutated"]):
            wr=m["write"];ids=wr["native_write_ids"]
            assert m["round"]==i and m["old_sha"]==sha==wr["initial_sha256"]
            assert m["new_sha"]==wr["final_sha256"]!=sha and m["stale_pin_rejected"]
            assert wr["mode"]=="indexed" and wr["copy_implementation"]=="data_only" and wr["fingerprint_implementation"]=="streamed"
            assert len(ids)==8 and ids==list(range(ids[0],ids[0]+8)) and wr["evictions"]==8 and wr["allocator_checks"]==8
            if prior_ids is not None:assert ids[0]==prior_ids[-1]+1
            assert m["external_pin_ms"]>0 and wr["total_ms"]>0 and [x["length"] for x in m["batches"]]==[1,16]
            assert m["batches"][0]["reference"]==m["batches"][1]["reference"][:1]
            bs=[batch(b,m["new_sha"],m["queries"],f["load"],m["external_pin_ms"],wr["total_ms"]) for b in m["batches"]]
            mutated.append(dict(round=i,initial_sha=sha,final_sha=m["new_sha"],write_ms=wr["total_ms"],external_pin_ms=m["external_pin_ms"],batches=bs))
            sha=m["new_sha"];prior_ids=ids
        rows.append(dict(kind=f["kind"],seed=f["seed"],load=f["load"],source_sha256=f["source_sha256"],
            acquisition_ticks=f["actual_acquisition_ticks"],external_pin_ms=f["external_pin_ms"],
            unique_queries=128,raw_exact_checks_per_strategy=len(w),verified_edges_per_strategy=sum(x["edges"] for x in w),
            batches=stats,mutations=mutated))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_DHT_CROSSOVER_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for f in rows:print(f["load"],f["seed"],[(b["length"],b["fastest_median"],round(b["stats"]["csr_mixed_both"]["closure_ratio"],3)) for b in f["batches"]],flush=True)
if __name__=="__main__":main()
