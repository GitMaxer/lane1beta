"""Audit actual rounded native local margin-step dynamics."""
import argparse,json,math
from pathlib import Path
import torch
from tools.probes.cam_phase37_audit import counts
from ziwago.organism.trainer_handoff import data_sha256

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1;samples=[]
    for r in rows:
        sample={}
        for mode,a in r["arms"].items():
            t=a["training"];p=r["new_pilot"];step=t["steps"];W=torch.tensor(step["start_W"],dtype=torch.float32)
            assert t["physical_ticks"]==p["physical_ticks"] and [x["frame_tick_ids"] for x in t["physical_receipts"]]==[x["frame_tick_ids"] for x in p["physical_receipts"]]
            assert [(r["tick_before"],r["tick_after"]) for r in p["query_receipts"]]==[(r["tick_before"],r["tick_after"]) for r in t["query_receipts"]]
            source={(x["pair_index"],x["position"]):x for x in t["credit_receipts"] if x["updated"]}
            s=dict(actual_positions=0,actual_nonzero_writes=0,actual_self_drift_max=0.,gain_sum=0.,before_loss_sum=0.,after_loss_sum=0.,margin_met=0,backtracked=0)
            for x in step["rows"]:
                g=source[(x["pair_index"],x["position"])];assert g["native_event"] and g["error_observed"] and g["target"]==x["target"] and g["physical_tick_ids"][-1]==x["tick"]
                v=torch.tensor(x["actual_read"],dtype=torch.float32);e=torch.tensor(x["actual_error"],dtype=torch.float32);z=v@W;col=x["target_col"]
                ce=-torch.softmax(z,dim=0);ce[col]+=1.
                assert torch.equal(e,ce) and data_sha256(z)==g["raw_logits_sha256"]==x["native_logits_sha256"]
                native=x["native_gain"];n=float(v.double().square().sum());peak=float(e.abs().max())
                if mode=="native":gain=native
                elif n==0 or peak==0 or native==0:gain=0.
                else:
                    limit=min(2*native,.25/(n*peak))
                    if mode=="normalized":gain=limit
                    else:
                        need=max((max(0.,.25-float(z[col].double()-z[j].double()))/max(1e-30,n*float(e[col].double()-e[j].double())) for j in range(len(e)) if j!=col),default=0.)
                        gain=min(limit,need)
                assert math.isclose(x["nominal_gain"],gain,rel_tol=0.,abs_tol=1e-12)
                before=W.clone();loss=float(-torch.log_softmax(z,dim=0)[col])
                for attempt in range(13):
                    W=before.clone();W.add_(torch.outer(v,e),alpha=gain)
                    after=v@W;al=float(-torch.log_softmax(after,dim=0)[col]);drift=float((after-z).abs().max())
                    if mode=="native" or (math.isfinite(al) and drift<=.250001 and al<=loss+1e-6): break
                    gain=gain*(.999 if attempt==0 else .5) if attempt<11 else 0.
                else:raise AssertionError("Rounded gain invalid")
                assert attempt==x["backtrack_attempts"] and math.isclose(x["actual_gain"],gain,rel_tol=0.,abs_tol=1e-12)
                assert data_sha256(W)==x["after_W_sha256"] and math.isclose(float((W-before).norm()),x["applied_norm"],rel_tol=0.,abs_tol=1e-7)
                assert loss==x["before_loss"] and al==x["after_loss"] and drift==x["self_logit_drift"]
                if mode!="native":assert drift<=.250001 and al<=loss+1e-6
                assert x["actual_nonzero_write"]==bool((W!=before).any())
                s["actual_positions"]+=1;s["actual_nonzero_writes"]+=x["actual_nonzero_write"];s["actual_self_drift_max"]=max(s["actual_self_drift_max"],drift)
                s["backtracked"]+=int(attempt>0);s["gain_sum"]+=gain;s["before_loss_sum"]+=loss;s["after_loss_sum"]+=al
                s["margin_met"]+=int(float(after[col]-after[torch.arange(len(after))!=col].max())>=.249999)
            assert len(source)==s["actual_positions"] and data_sha256(W)==step["end_W_sha256"]
            s["language"]=counts(a["evaluation"]);sample[mode]=s
        samples.append(dict(seed=r["seed"],arms=sample))
    return dict(status="AUDITED_NATIVE_EXACT_LOCAL_MARGIN_STEP",source_sha256=rows[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
