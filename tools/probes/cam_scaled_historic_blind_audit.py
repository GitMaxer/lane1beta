"""Audit scaled historic guard and frozen development-only history-blind controls."""
import argparse,json,math,random
from pathlib import Path
import torch
from tools.probes.cam_phase67_audit import audit as historic_audit
from tools.probes.cam_phase37_audit import counts
from ziwago.organism.trainer_handoff import data_sha256

def audit(dev,test):
    donor=dev["donor"];assert donor==test["donor"] and [f["seed"] for f in dev["fixtures"]]==[811,813]
    assert all(f["source_sha256"]==donor["source_sha256"] for f in dev["fixtures"]+test["fixtures"])
    historic_audit(dev["fixtures"])
    ratios=[];n_sum=g_sum=0.
    for r in dev["fixtures"]:
        native=r["arms"]["native"]["training"]["steps"]["rows"];guard=r["arms"]["random"]["training"]["steps"]["rows"]
        n_sum+=sum(x["applied_norm"] for x in native);g_sum+=sum(x["applied_norm"] for x in guard)
        ratios.extend(float(x["actual_gain"]/x["native_gain"]) if x["native_gain"]>0 else 0. for x in guard)
    locked=list(ratios);random.Random(1737).shuffle(locked)
    assert donor["raw_ratios"]==ratios and donor["shuffled_ratios"]==locked and donor["shuffle_seed"]==1737
    assert donor["native_applied_norm_sum"]==n_sum and donor["guard_applied_norm_sum"]==g_sum and donor["constant"]==min(1.,g_sum/max(n_sum,1e-30))
    filtered=[dict(f,arms={k:v for k,v in f["arms"].items() if not k.startswith("blind")}) for f in test["fixtures"]]
    history=historic_audit(filtered);samples=[]
    for f,h in zip(test["fixtures"],history["samples"],strict=True):
        assert f["seed"] not in donor["dev_seeds"] and f["geometry"]=={"columns":4,"neurons_per_column":256,"top_k":2}
        modes={}
        for mode,a in f["arms"].items():
            t=a["training"];step=t["steps"];rows=step["rows"]
            if not mode.startswith("blind"):
                metrics=dict(h["arms"][mode],historical_retained=sum(step["end_margins"][i]>0 for i in step["eligible"]))
            else:
                assert step["donor_sha256"]==data_sha256(donor) and step["ratios"]==locked and step["constant"]==donor["constant"]
                source={(r["pair_index"],r["position"]):r for r in t["credit_receipts"] if r["updated"]}
                assert t["physical_ticks"]==f["new_pilot"]["physical_ticks"]
                assert [v["frame_tick_ids"] for v in t["physical_receipts"]]==[v["frame_tick_ids"] for v in f["new_pilot"]["physical_receipts"]]
                W=torch.tensor(step["start_W"],dtype=torch.float32);initial=W.clone()
                for ordinal,r in enumerate(rows):
                    g=source[(r["pair_index"],r["position"])]
                    assert r["ordinal"]==ordinal and g["native_event"] and g["error_observed"] and g["target"]==r["target"] and g["physical_tick_ids"][-1]==r["tick"]
                    x=torch.tensor(r["actual_read"],dtype=torch.float32);e=torch.tensor(r["actual_error"],dtype=torch.float32);z=x@W
                    ce=-torch.softmax(z,dim=0);ce[r["target_col"]]+=1.
                    assert torch.equal(e,ce) and data_sha256(z)==r["native_logits_sha256"]==g["raw_logits_sha256"]
                    ratio=donor["constant"] if mode=="blind_const" else locked[ordinal%len(locked)]
                    assert ratio==r["ratio"] and r["actual_gain"]==r["native_gain"]*ratio
                    before=W.clone();W.add_(torch.outer(x,e),alpha=r["actual_gain"])
                    assert data_sha256(W)==r["after_W_sha256"] and math.isclose(float((W-before).norm()),r["applied_norm"],abs_tol=1e-7)
                assert len(source)==len(rows) and data_sha256(W)==step["end_W_sha256"]
                native=f["arms"]["native"]["training"]["steps"];bank=native["historical_bank"];diag=step["history_diagnostic"];assert diag["bank_sha256"]==native["bank_sha256"]
                X=torch.tensor([v["feature"] for v in bank],dtype=torch.float32);y=torch.tensor(native["target_cols"])
                def gaps(M):
                    z=torch.stack([x@M for x in X]);return (z.gather(1,y[:,None])-z).masked_fill(torch.arange(M.shape[1])[None,:]==y[:,None],float("inf")).min(1).values.tolist()
                assert gaps(initial)==diag["initial_margins"] and gaps(W)==diag["end_margins"]
                elig=[i for i,v in enumerate(diag["initial_margins"]) if v>1e-5];assert elig==diag["eligible"]
                metrics=dict(eligible=len(elig),historical_correct_start=len(elig),historical_correct_end=sum(v>0 for v in diag["end_margins"]),selected=0,
                    native_events=len(rows),historical_retained=sum(diag["end_margins"][i]>0 for i in elig),language=counts(a["evaluation"]))
            modes[mode]=dict(**metrics,realized_norm_sum=sum(x["applied_norm"] for x in rows),nonzero_writes=sum(x["applied_norm"]>0 for x in rows),
                physical_ticks=t["physical_ticks"],evaluation_ticks=a["evaluation"]["physical_ticks"])
        samples.append(dict(seed=f["seed"],arms=modes))
    return dict(status="AUDITED_SCALED_HISTORIC_WITH_FROZEN_BLIND_CONTROLS",source_sha256=donor["source_sha256"],donor=donor,samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dev",type=Path,required=True);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.dev.read_text()),json.loads(a.input.read_text()))
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
