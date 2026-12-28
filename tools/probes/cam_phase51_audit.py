"""Recompute target-free route decisions and local activation/physiology receipts."""
import argparse,json,math,random
from pathlib import Path
import torch
from tools.probes.cam_phase37_audit import counts
from ziwago.organism.trainer_handoff import data_sha256

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    totals={};samples=[]
    for r in rows:
        p=r["policy"];cal=r["calibration"]
        ent=sorted(x["entropy"] for x in cal if not x["forced"] and x["native_k"]>=3)
        assert p["calibration_sha256"]==data_sha256(cal) and p["threshold"]==ent[(len(ent)-1)//2] and p["sample_count"]==len(ent)
        base=r["arms"]["observe"];native_ticks=[x["physical_tick"] for x in base["routing"]]
        sample={}
        for mode,a in r["arms"].items():
            route=a["routing"];assert [x["physical_tick"] for x in route]==native_ticks
            assert len(route)==a["training"]["physical_ticks"]==r["new_pilot"]["physical_ticks"]
            assert [x["frame_tick_ids"] for x in a["training"]["physical_receipts"]]==[x["frame_tick_ids"] for x in r["new_pilot"]["physical_receipts"]]
            stats=dict(ticks=len(route),actual_experts=0,eligible=0,forced=0,chosen_two=0,actual_active_neurons=0,measured_load=0.,spikes=0.,min_atp=1.)
            consumed=0
            for i,x in enumerate(route):
                assert x["ordinal"]==i and x["source_sha256"]==r["source_sha256"] and x["cortex_complete"]
                logits=torch.tensor(x["logits"],dtype=torch.float32);n=len(logits)
                prob=torch.softmax(logits.double(),dim=0);h=float(-(prob*prob.clamp_min(torch.finfo(prob.dtype).tiny).log()).sum()/math.log(n))
                assert abs(h-x["entropy"])<1e-12
                k=x["native_k"]
                if x["forced"]:
                    assert set(x["forced_ids"])==set(x["active_ids"]);stats["forced"]+=1
                elif k>=3:
                    stats["eligible"]+=1
                    if mode=="low":k=2
                    elif mode=="adaptive":k=k if h>=p["threshold"] else 2
                    elif mode=="yoked":k=r["yoked_plan"][consumed];consumed+=1
                assert k==x["chosen_k"]==x["actual_experts"]==len(x["active_ids"])
                if not x["forced"]:
                    vals,ids=torch.topk(logits,k);assert ids.tolist()==x["active_ids"]
                else:
                    ids=torch.tensor(x["active_ids"]);vals=logits[ids]
                expected=torch.zeros(n);expected[ids]=torch.softmax(vals,dim=0)
                assert torch.allclose(expected,torch.tensor(x["gates"]),rtol=0.,atol=1e-7)
                fired=torch.zeros(n);fired[ids]=1.
                expected_theta=torch.tensor(x["theta_before"])+.015*(fired-k/n)
                assert torch.allclose(expected_theta,torch.tensor(x["theta_after"]),rtol=0.,atol=1e-7)
                assert all(x["zone_spikes"][j]==0 for j in range(n) if j not in x["active_ids"])
                assert len(x["measured_load"])==n and min(x["measured_load"])>=0
                stats["actual_experts"]+=k;stats["chosen_two"]+=int(k==2);stats["actual_active_neurons"]+=x["actual_active_neurons"]
                stats["measured_load"]+=sum(x["measured_load"]);stats["spikes"]+=sum(x["zone_spikes"]);stats["min_atp"]=min(stats["min_atp"],min(x["atp"]))
            if mode=="yoked":assert consumed==len(r["yoked_plan"])
            stats["language"]=counts(a["evaluation"]);sample[mode]=stats
            s=totals.setdefault(mode,{k:0 for k in stats if k not in ("language","min_atp")})
            for k,v in stats.items():
                if k not in ("language","min_atp"):s[k]+=v
        assert sorted(x["chosen_k"] for x in r["arms"]["adaptive"]["routing"] if not x["forced"] and x["native_k"]>=3)==sorted(r["yoked_plan"])
        assert sample["adaptive"]["eligible"]==sample["yoked"]["eligible"] and sample["adaptive"]["actual_experts"]==sample["yoked"]["actual_experts"]
        samples.append(dict(seed=r["seed"],arms=sample))
    return dict(status="AUDITED_NATIVE_MATCHED_ROUTE_BUDGET",source_sha256=rows[0]["source_sha256"],samples=samples,totals=totals,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res["totals"],indent=2))
if __name__=="__main__":main()
