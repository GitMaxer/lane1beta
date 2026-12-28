"""Audit exact native checkpoint reconstruction and code-table byte accounts."""
import argparse,json
from pathlib import Path
def audit(data):
    fixtures=data["fixtures"];assert len({r["source_sha256"] for r in fixtures})==1
    samples=[]
    def storage(s):
        assert s["references"]>=s["unique_codes"]>0
        assert s["code_storage_bytes"]==s["unique_codes"]*s["n_blocks"]
        assert s["block_len"]<=256 and s["n_blocks"]<=256
        return s
    for f in fixtures:
        assert f["initial_restored"] and f["canonical_logical_sha"]==f["storage"]["logical_sha256"]
        a,b=f["native"]["canonical"],f["native"]["restored"];assert a==b
        e=a["exercise"];assert len(e["physical"])==48 and len(e["graph"])==f["load"]
        assert all(y["tick"]==x["tick"]+1 for x,y in zip(e["physical"],e["physical"][1:]))
        samples.append(dict(seed=f["seed"],load=f["load"],training_ticks=f["training_ticks"],matched_physical_ticks=48,matched_graph_queries=len(e["graph"]),storage=storage(f["storage"]),native_exact=True))
    for f in data["standalone"]:
        assert f["exact"] and f["actual_native_stores"]==f["load"] and f["matched_queries"]>0
        storage(f["storage"])
    return dict(status="AUDITED_NATIVE_EXACT_DHT_CODE_CHECKPOINT",source_sha256=fixtures[0]["source_sha256"],samples=samples,standalone=data["standalone"],G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text()))
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
