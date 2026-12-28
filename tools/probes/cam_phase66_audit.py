"""Audit actual scaled native SLL plasticity-factor separation."""
import argparse,json
from pathlib import Path
from tools.probes.cam_phase37_audit import counts

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1;samples=[]
    totals=dict(actual_learning_ticks=0,actual_matched_new_ticks=0,actual_evaluation_ticks=0)
    for r in rows:
        assert r["geometry"]=={"columns":4,"neurons_per_column":256,"top_k":2}
        totals["actual_learning_ticks"]+=r["old_training"]["physical_ticks"]
        base=r["arms"]["native"];sample={}
        for name,a in r["arms"].items():
            t=a["training"];p=r["new_pilot"]
            assert t["physical_ticks"]==p["physical_ticks"]
            assert [v["frame_tick_ids"] for v in t["physical_receipts"]]==[v["frame_tick_ids"] for v in p["physical_receipts"]]
            assert [(v["tick_before"],v["tick_after"]) for v in t["query_receipts"]]==[(v["tick_before"],v["tick_after"]) for v in p["query_receipts"]]
            assert a["start_hashes"]==base["start_hashes"]
            assert a["representation_enabled"]==(name in ("native","mesh_credit_off"))
            assert a["mesh_credit_enabled"]==(name in ("native","representation_off"))
            if not a["representation_enabled"]:
                for k in ("temporal","mesh_encoder"):
                    assert a["actual_weight_changes"][k]==0 and a["start_hashes"][k]==a["end_hashes"][k]
            if not a["mesh_credit_enabled"]:
                for k in ("zonal","recurrent"):
                    assert a["actual_weight_changes"][k]==0 and a["start_hashes"][k]==a["end_hashes"][k]
            assert all(v>=0 for v in a["actual_weight_changes"].values())
            totals["actual_matched_new_ticks"]+=t["physical_ticks"];totals["actual_evaluation_ticks"]+=a["evaluation"]["physical_ticks"]
            sample[name]=dict(changes=a["actual_weight_changes"],language=counts(a["evaluation"]))
        samples.append(dict(seed=r["seed"],arms=sample))
    return dict(status="AUDITED_SCALED_NATIVE_SLL_PLASTICITY_FACTORIAL",source_sha256=rows[0]["source_sha256"],samples=samples,totals=totals,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
