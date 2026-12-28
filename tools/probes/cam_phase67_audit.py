"""Independent audit of actual fixed observed native historical feature margins."""
import argparse,json,math,random
from pathlib import Path
import torch
from tools.probes.cam_phase37_audit import counts
from ziwago.organism.trainer_handoff import data_sha256

def audit(fixtures):
    assert len({r["source_sha256"] for r in fixtures})==1;samples=[]
    for r in fixtures:
        p=r["new_pilot"];sample={}
        for mode,arm in r["arms"].items():
            t=arm["training"];s=t["steps"];W=torch.tensor(s["start_W"],dtype=torch.float32)
            assert t["physical_ticks"]==p["physical_ticks"] and [x["frame_tick_ids"] for x in t["physical_receipts"]]==[x["frame_tick_ids"] for x in p["physical_receipts"]]
            assert [(x["tick_before"],x["tick_after"]) for x in t["query_receipts"]]==[(x["tick_before"],x["tick_after"]) for x in p["query_receipts"]]
            bank=[dict(**{k:v for k,v in x.items() if k!="feature"},feature=torch.tensor(x["feature"],dtype=torch.float32)) for x in s["historical_bank"]]
            assert data_sha256(bank)==s["bank_sha256"]
            # The actual token index mapping must be in the raw receipt; do
            # not derive or presume contiguous external token IDs.
            X=[x["feature"] for x in bank];y=s["target_cols"]
            def gaps(weights,i):
                z=X[i]@weights
                return [(j,float(z[y[i]]-z[j])) for j in range(len(z)) if j!=y[i]]
            initial=[min(v for j,v in gaps(W,i)) for i in range(len(X))]
            assert initial==s["initial_margins"]
            eligible=[i for i,v in enumerate(initial) if v>1e-5];assert eligible==s["eligible"]
            if mode=="native":ids=[]
            elif mode=="all":ids=eligible
            elif mode=="random":ids=sorted(random.Random(r["seed"]).sample(eligible,min(len(eligible),8)))
            else:ids=sorted(sorted(eligible,key=lambda i:(initial[i],i))[:8])
            assert ids==s["selected"]
            floors=[float((torch.tensor(initial[i],dtype=torch.float32)-.10).clamp_min(0.)) for i in ids];assert floors==s["floors"]
            source={(x["pair_index"],x["position"]):x for x in t["credit_receipts"] if x["updated"]}
            applied=0;limited=0;zero=0;checks=0
            for row in s["rows"]:
                g=source[(row["pair_index"],row["position"])]
                assert g["native_event"] and g["error_observed"] and g["target"]==row["target"] and g["physical_tick_ids"][-1]==row["tick"]
                x=torch.tensor(row["actual_read"],dtype=torch.float32);e=torch.tensor(row["actual_error"],dtype=torch.float32);z=x@W
                ce=-torch.softmax(z,dim=0);ce[row["target_col"]]+=1.
                assert torch.equal(e,ce) and data_sha256(z)==row["native_logits_sha256"]==g["raw_logits_sha256"]
                gain=row["native_gain"]
                for i,floor in zip(ids,floors):
                    overlap=float(X[i].double()@x.double())
                    for j,gap in gaps(W,i):
                        assert gap>=floor
                        derivative=overlap*float(e[y[i]].double()-e[j].double())
                        if derivative<0:gain=min(gain,max(0.,gap-floor)/-derivative)
                assert math.isclose(gain,row["nominal_gain"],abs_tol=1e-10,rel_tol=0.)
                before=W.clone()
                for attempt in range(13):
                    W=before.clone();W.add_(torch.outer(x,e),alpha=gain)
                    slack=[v-floor for i,floor in zip(ids,floors) for j,v in gaps(W,i)]
                    if not slack or min(slack)>=0:break
                    gain=gain*(.999 if attempt==0 else .5) if attempt<11 else 0.
                else:raise AssertionError("Rounded historical floor invalid")
                assert attempt==row["backtracks"] and math.isclose(gain,row["actual_gain"],abs_tol=1e-10,rel_tol=0.)
                assert data_sha256(W)==row["after_W_sha256"] and math.isclose(float((W-before).norm()),row["applied_norm"],abs_tol=1e-7,rel_tol=0.)
                if slack:assert min(slack)==row["min_floor_slack"]
                assert row["margin_checks"]==attempt+1 if ids else row["margin_checks"]==0
                applied+=int(row["applied_norm"]>0);limited+=int(gain<row["native_gain"]);zero+=int(gain==0);checks+=row["margin_checks"]
            assert len(source)==len(s["rows"]) and data_sha256(W)==s["end_W_sha256"]
            final=[min(v for j,v in gaps(W,i)) for i in range(len(X))];assert final==s["end_margins"]
            sample[mode]=dict(eligible=len(eligible),selected=len(ids),historical_correct_start=len(eligible),historical_correct_end=sum(v>0 for v in final),
                protected_min_slack=min((final[i]-f for i,f in zip(ids,floors)),default=None),native_events=len(source),nonzero=applied,limited=limited,zero=zero,
                exact_margin_checks=checks,language=counts(arm["evaluation"]))
        samples.append(dict(seed=r["seed"],arms=sample))
    return dict(status="AUDITED_NATIVE_EXACT_HISTORICAL_MARGIN",samples=samples,source_sha256=fixtures[0]["source_sha256"],G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
