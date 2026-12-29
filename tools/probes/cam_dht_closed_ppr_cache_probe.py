"""Native exact closed PPR cache and vector similarity factorial."""
import argparse,gzip,json
from pathlib import Path
from tools.probes.cam_dht_batch_similarity_probe import workload
from tools.probes.cam_dht_write_index_probe import native,stress

MODES=("native","compiled","ppr_cache","compiled_both")

def run(h,ops,source,repeats):return workload(h,ops,source,repeats,modes=MODES)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=("native","stress"),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=(native if a.kind=="native" else stress)(a.seed,a.load,workload_fn=run)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_DHT_CLOSED_PPR_CACHE",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    print(a.kind,a.seed,a.load,[(m,r["receipts"][m]["kernel_ms"],r["receipts"][m]["total_ms"],r["receipts"][m]["episode_new_rows"],r["receipts"][m]["concept_new_rows"]) for r in row["repeats"] for m in MODES],flush=True)
if __name__=="__main__":main()
