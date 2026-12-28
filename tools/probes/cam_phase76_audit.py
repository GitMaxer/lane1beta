"""Independent exact native retrieval/consumer and cost receipt parity."""
import argparse,json,statistics
from pathlib import Path
MODES=("plain","observe","compiled","compiled_identity")
def audit(rows):
    assert len({x["source_sha256"] for x in rows})==1;samples=[]
    for f in rows:
        assert f["initial_restored"] and f["stale_rejected"] and f["stored"]==f["load"]
        assert f["native_identity_count"]>=f["unique_codes"]>0
        assert all(f["outputs"][mode]==f["outputs"]["plain"] for mode in MODES)
        assert all(f["life"][mode]["rows"]==f["life"]["plain"]["rows"] for mode in MODES)
        assert len(f["life"]["plain"]["rows"])==12
        assert len(f["outputs"]["plain"])==len(f["queries"])
        assert len({tuple(x) for x in f["orders"]})==4
        stats={}
        for m in MODES:
            tr=f["timing"][m];assert len(tr)==4
            if m=="plain":assert all(x["receipt"] is None for x in tr)
            else:
                for x,y in zip(tr,f["timing"]["observe"],strict=True):
                    r=x["receipt"];assert r["mode"]==m and r["calls"]==y["receipt"]["calls"]
                    if m=="observe":assert r["compiled_calls"]==0
                    else:assert r["compiled_calls"]+r["unsupported_fallbacks"]==r["calls"]
            stats[m]=dict(median_query_seconds=statistics.median(x["query_seconds"] for x in tr),median_setup_seconds=statistics.median(x["setup_seconds"] for x in tr),
                         actual_similarity_calls=sum(x["receipt"]["calls"] for x in tr if x["receipt"] is not None),
                         actual_compiled_calls=sum(x["receipt"]["compiled_calls"] for x in tr if x["receipt"] is not None))
        samples.append(dict(seed=f["seed"],load=f["load"],training_ticks=f["training_ticks"],unique_codes=f["unique_codes"],identity_count=f["native_identity_count"],
                          query_pairs_per_mode=4*len(f["queries"]),life_ticks_per_mode=12,build_seconds=f["build_seconds"],timing=stats))
    return dict(status="AUDITED_NATIVE_EXACT_COMPILED_BLOCK_SIMILARITY",source_sha256=rows[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
