"""Ordered CSR first-scatter comparison and actual raw reference checks."""
import argparse,gzip,json,tracemalloc
from pathlib import Path
from tools.probes.cam_dht_batch_similarity_probe import workload
from tools.probes.cam_dht_write_index_probe import native,stress
from ziwago.research.cam_dht_batch_similarity import Query,closed_query_batch
from ziwago.research.cam_dht_csr_ppr import compile_native,propagate,exact_witness

MODES=("native","csr_both","csr_scatter_both")

def scratch(h,q):
    # Actual native seed retrieval and same policy, no synthetic p0.
    d=h.retrieve_multiprobe(q.slots,ca1_mismatch=.35,top_k=3)
    p0={i:max(.1,s) for i,s in zip(d["top_episode_ids"],d["top_scores"],strict=True)}
    total=sum(p0[k] for k in sorted(p0))
    if not total:return {}
    p0={k:p0[k]/total for k in sorted(p0)}
    c_seeds=[]
    for i in p0:c_seeds.extend(h.episode_to_concepts.get(i,[]))
    seeds={"episode":p0}
    if c_seeds:seeds["concept"]={c:1./len(c_seeds) for c in c_seeds}
    graphs=compile_native(h);receipt={}
    for kind,p in seeds.items():
        out={};peaks={}
        for strategy in ("first_sort","first_scatter"):
            tracemalloc.start();result=propagate(graphs[kind],p,.85,3,prune=kind=="episode",strategy=strategy)
            _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            out[strategy]=result;peaks[strategy]=peak
        assert exact_witness(out["first_sort"],out["first_scatter"])
        receipt[kind]=dict(actual_seed_count=len(p),edge_visits=out["first_sort"][2],python_peak_bytes=peaks)
    return receipt

def run(h,ops,source,repeats):
    r=workload(h,ops,source,repeats,modes=MODES)
    queries=tuple(Query(tuple(tuple(c) for c in q["slots"]),q["mismatch"],q["top_k"]) for q in r["queries"])
    vr={}
    for mode in ("csr_verify","csr_scatter_verify"):
        output,verify=closed_query_batch(h,queries,mode=mode,owner_sha256=r["initial_sha"],source_sha256=source,disposable=True)
        assert output==r["reference"] and verify["csr_exact_checks"]==verify["csr_episode_calls"]+verify["csr_concept_calls"]
        vr[mode]=verify
    assert vr["csr_verify"]["csr_witnesses"]==vr["csr_scatter_verify"]["csr_witnesses"]
    r["untimed_verify"]=vr
    r["scratch"]=scratch(h,queries[0]) if len(h.episodes_vsa) in (1024,9600) else {}
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=("native","stress"),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=(native if a.kind=="native" else stress)(a.seed,a.load,workload_fn=run)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_CSR_SCATTER",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    print(a.kind,a.seed,a.load,[(m,r["receipts"][m]["kernel_ms"],r["receipts"][m]["total_ms"],r["receipts"][m]["csr_propagation_ms"]) for r in row["repeats"] for m in MODES],row["scratch"],flush=True)
if __name__=="__main__":main()
