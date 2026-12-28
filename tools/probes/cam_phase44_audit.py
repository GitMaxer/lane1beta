"""Audit exact native delta-ranked/recency/uniform reservoir source and replay."""
import argparse,json,random
from pathlib import Path
import torch

from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_phase37_audit import reconstruct,counts


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    samples=[];live={}
    for r in rows:
        arms={};assert len({a["normalized_old"] for a in r["arms"].values()})==1==len({a["normalized_new"] for a in r["arms"].values()})
        full=r["arms"]["full"];ref_old=full["old_training"]["gate"]["rows"];ref_new=full["new_training"]["gate"]["rows"]
        actual_live={"no_replay":counts(r["ordinary_no_replay"])}
        for name,a in r["arms"].items():
            old=a["old_training"];new=a["new_training"];g=old["gate"]["rows"];cap=old["capture"]
            assert g==ref_old and new["gate"]["rows"]==ref_new
            assert old["physical_ticks"]==r["old_pilot"]["physical_ticks"]
            assert [v["frame_tick_ids"] for v in old["physical_receipts"]]==[v["frame_tick_ids"] for v in r["old_pilot"]["physical_receipts"]]
            by={(x["pair_index"],x["position"]):x for x in g}
            if name=="full":
                assert len(a["historical_bank"])==len(g);retained=g
            else:
                obs=cap["observed_priorities"];assert len(obs)==len(g)==cap["actual_observed_events"]
                rng=random.Random(cap["retention_seed"]);scores={}
                for x,y in zip(obs,g,strict=True):
                    slot=(y["pair_index"],y["position"]);assert tuple(x["slot"])==slot
                    assert x["feature_sha256"]==data_sha256(torch.tensor(y["actual_read"],dtype=torch.float32))
                    assert x["target"]==y["target"] and x["tick"]==y["native_tick"] and x["applied_norm"]==y["actual_applied_norm"]
                    assert x["after_projector_sha256"]==y["after_projector_sha256"] and y["actual_projector_write"]
                    value=y["actual_applied_norm"] if name=="delta" else float(y["native_tick"]) if name=="recent" else rng.random()
                    assert x["score"]==value;scores[slot]=(value,-y["native_tick"])
                winners=set(sorted(scores,key=scores.get,reverse=True)[:r["budget"]])
                retained=[y for y in g if (y["pair_index"],y["position"]) in winners]
                slots=[(y["pair_index"],y["position"]) for y in retained]
                assert cap["retained_slots"]==[list(k) for k in slots]
                assert len(a["historical_bank"])==len(slots)==r["budget"]
                for b,key in zip(a["historical_bank"],slots,strict=True):
                    y=by[key]
                    assert tuple(b["retention_slot"])==key and b["actual_applied_norm"]==y["actual_applied_norm"]
                    assert b["after_projector_sha256"]==y["after_projector_sha256"] and b["retention_score"]==scores[key][0]
            # Independent old source/actual W replay reconstruction for
            # retained rows, with all original physical credit receipts.
            old_filtered={**old,"gate":{**old["gate"],"rows":retained}}
            rec=reconstruct({**a,"source_sha256":r["source_sha256"],"old_training":old_filtered,
                             "arms":{"error":a}})["error"]
            assert rec["events"]==r["budget"]
            actual_live[name]=counts(a["evaluation"])
            arms[name]=dict(observed=len(g),retained=len(retained),feature_bytes=cap["feature_bytes"],
                            owner_bytes=a["accounted_owner_bytes"],historical=rec)
        for name,groups in actual_live.items():
            dest=live.setdefault(name,{})
            for k,vals in groups.items():
                target=dest.setdefault(k,{})
                for field,value in vals.items():target[field]=target.get(field,0)+value
        samples.append(dict(seed=r["seed"],arms=arms,live=actual_live))
    return dict(status="AUDITED_NATIVE_EXACT_EVENT_RESERVOIR",source_sha256=rows[0]["source_sha256"],samples=samples,live=live,
                G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
