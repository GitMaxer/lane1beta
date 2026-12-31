"""Aggregate independent Y25 receipts without assuming throughput gain."""
import argparse,json,statistics
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs=2,type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    aud=[];owners=[]
    for path in a.raw:
        d=Path(__file__).parent/"evidence"/(path.stem+".audit.json")
        result=json.load(d.open());assert result["status"]=="INDEPENDENT_Y25_NATIVE_PARITY_PASS"
        aud.append(result)
        raw=[json.loads(l)for l in path.open()];reports=[r for r in raw if r["stage"]=="parity"];t=raw[-1]
        assert t["status"]=="COMPLETE"and len(reports)==8
        stock=sum(r["stock_seconds"]for r in reports);fast=sum(r["adaptive_seconds"]for r in reports)
        held=[r for r in reports if r["tag"].startswith("held-")]
        hs=sum(r["stock_seconds"]for r in held);hf=sum(r["adaptive_seconds"]for r in held)
        owners.append(dict(seed=t["seed"],stock_seconds=stock,adaptive_seconds=fast,paired_speedup=stock/fast,held_stock_seconds=hs,held_adaptive_seconds=hf,held_speedup=hs/hf,per_batch_speedup=[r["stock_seconds"]/r["adaptive_seconds"]for r in reports],selected_held=sum(r["selected"]for r in held),unique_held=sum(r["unique"]for r in held),held_exact=result["held_exact"],adaptive_calls=t["adaptive_calls"],stock_fallbacks=t["stock_fallbacks"],rss_kib=t["rss_kib"],wall_s=t["wall_s"],index_rebuilds=t["index_rebuilds"],index_probes=t["index_probes"],index_examined=t["index_examined"]))
    out=dict(owners=owners,seeds=[o["seed"]for o in owners],aggregate={k:sum(r[k]for r in aud)for k in ("raw_bytes","typed_arrays","score_vectors","train_ticks","eval_ticks","captured_events","matched_cases","actual_receipt_field_comparisons","held_exact","geometry_checks")},paired_speedup=sum(o["stock_seconds"]for o in owners)/sum(o["adaptive_seconds"]for o in owners),held_speedup=sum(o["held_stock_seconds"]for o in owners)/sum(o["held_adaptive_seconds"]for o in owners),independent_audits=len(aud),semantic_dose_comparison_to_y24=False,execution_permitted=False)
    out["aggregate"]["full_vocabulary_scalars"]=out["aggregate"]["score_vectors"]*50257
    with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(out,sort_keys=True))
if __name__=="__main__":main()
