"""Ordered CSR PPR factorial and untimed raw scalar-reference replay."""
import argparse,gzip,json
from pathlib import Path
from tools.probes.cam_dht_batch_similarity_probe import workload
from tools.probes.cam_dht_write_index_probe import native,stress
from ziwago.research.cam_dht_batch_similarity import Query,closed_query_batch

MODES=("native","compiled_both","csr","csr_both")

def run(h,ops,source,repeats):
    r=workload(h,ops,source,repeats,modes=MODES)
    queries=tuple(Query(tuple(tuple(c) for c in q["slots"]),q["mismatch"],q["top_k"]) for q in r["queries"])
    output,verify=closed_query_batch(h,queries,mode="csr_verify",owner_sha256=r["initial_sha"],source_sha256=source,disposable=True)
    assert output==r["reference"] and verify["csr_exact_checks"]==verify["csr_episode_calls"]+verify["csr_concept_calls"]
    r["untimed_verify"]=verify
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=("native","stress"),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=(native if a.kind=="native" else stress)(a.seed,a.load,workload_fn=run)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_CSR_PPR",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    print(a.kind,a.seed,a.load,[(m,r["receipts"][m]["kernel_ms"],r["receipts"][m]["total_ms"],r["receipts"][m]["csr_array_bytes"]) for r in row["repeats"] for m in MODES],row["untimed_verify"]["csr_exact_checks"],flush=True)
if __name__=="__main__":main()
