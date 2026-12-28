"""Audit closed versioned batch exact outputs and actual guard counts."""
import argparse,json,statistics
from pathlib import Path
def audit(fixtures):
    samples=[]
    for f in fixtures:
        assert f["initial_restored"] and f["stored"]==f["load"]
        for r in f["batches"]:
            a,b=[r["values"][m] for m in ("per_query","deferred")]
            assert all(a[k]==b[k] for k in ("decision","rows","receipts"))
            assert len(a["rows"])==r["n"] and len(a["receipts"])==2*r["n"]
            allowed=set(a["decision"]["allowed_ids"])
            for x in a["rows"]:
                assert set(x["direct"]["top_episode_ids"])<=allowed
                assert set(x["ppr"]["ranked_episode_ids"]+x["ppr"]["multi_hop_chain_ids"])<=allowed and not x["ppr"]["concept_chain"]
            g,h=a["guard"],b["guard"]
            assert g["gate_calls"]==h["gate_calls"] and g["checked"]==g["gate_calls"] and g["deferred"]==0 and h["checked"]==0 and h["deferred"]==h["gate_calls"]
            assert g["batch_boundary_bank_checks"]==h["batch_boundary_bank_checks"]==2
            assert len(r["orders"])==4 and set(tuple(x) for x in r["orders"])=={("per_query","deferred"),("deferred","per_query")}
            t1=statistics.median(r["timing"]["per_query"]);t2=statistics.median(r["timing"]["deferred"])
            samples.append(dict(seed=f["seed"],load=f["load"],n=r["n"],per_query_guard_checks=g["checked"]+2,deferred_guard_checks=2,
                median_per_query_seconds=t1,median_deferred_seconds=t2,ratio=t1/t2,actual_query_pairs=r["n"]*8))
    assert len({f["source_sha256"] for f in fixtures})==1
    return dict(status="AUDITED_NATIVE_EXACT_CLOSED_VERSION_BATCH",source_sha256=fixtures[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
