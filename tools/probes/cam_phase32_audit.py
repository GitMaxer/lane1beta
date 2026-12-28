"""Recompute the native bitguard rule from captured exact FP32 trajectory bytes."""
import argparse,base64,json
from pathlib import Path
import numpy as np


def audit(data):
    rule=data["rule"];mu=np.asarray(rule["mean"]);sd=np.asarray(rule["scale"]);w=np.asarray(rule["weight"]);intercept=rule["intercept"]
    assert set(data["train_seeds"]).isdisjoint(data["dev_seeds"])
    assert not (set(data["train_seeds"])|set(data["dev_seeds"])|set(data["historical_seeds"]))&set(data["reserve_seeds"])
    trials=data["calibration"]["trials"];feasible=[x for x in trials if x["metrics"]["unknown_false_admitted"]==0]
    best=max(feasible,key=lambda x:(x["metrics"]["correct_known_bits"],-x["metrics"]["unknown_false_admitted"],x["ridge"],x["threshold"]))
    assert data["calibration"]["ridge"]==best["ridge"] and rule["threshold"]==best["threshold"]
    result={}
    for name,value in data["cohorts"].items():
        totals={k:0 for k in ("actual_native_calls","guarded_calls","candidate_bits","selected_bits","out_of_domain_calls",
                              "nonbinary_controls","known_corrected","known_damaged","native_terminal_mismatch")}
        metrics={}
        for row in value["fixtures"]:
            bank=np.asarray(row["bank"],dtype=bool)
            arms={k:np.asarray(v["bits"],dtype=bool) for k,v in row["arms"].items()}
            cue=arms["cue"];n=len(bank)
            assert len(row["actual_receipts"])==len(cue)
            totals["nonbinary_controls"]+=int(row["nonbinary_control"]["source"]=="native_unmodified")
            totals["native_terminal_mismatch"]+=int(not row["nominal_batched_equal"])
            for i,rec in enumerate(row["actual_receipts"]):
                totals["actual_native_calls"]+=1
                if rec["source"]!="guarded_cue":
                    assert np.array_equal(arms["guard"][i],arms["nominal"][i])
                    totals["out_of_domain_calls"]+=1;continue
                totals["guarded_calls"]+=1
                state=np.frombuffer(base64.b64decode(rec["trajectory_fp32_base64"],validate=True),dtype="<f4").reshape(rec["trajectory_shape"]).astype(float)
                state=state.reshape(-1,rule["width"]);raw=state[0]>0;now=state[1:];last=now[-1]>0
                assert len(state)==rec["nominal_steps"]+1
                assert np.array_equal(raw,cue[i]) and np.array_equal(last,arms["nominal"][i])
                assert rec["raw_bits"]==raw.astype(int).tolist() and rec["actual_terminal_bits"]==last.astype(int).tolist()
                disagreement=(now>0)!=raw;candidate=np.any(disagreement,axis=0)
                margin=now*np.where(raw,-1.,1.);best_margin=np.max(margin,axis=0)
                freq=np.sum(disagreement,axis=0)/len(now);load=rec["load"];b=raw.astype(float)
                x=np.column_stack((b,np.full_like(b,load),np.full_like(b,b.mean()),margin[0],margin[-1],margin.mean(0),best_margin,
                    freq,disagreement[0],disagreement[-1],np.full_like(b,disagreement[0].mean()),np.full_like(b,disagreement[-1].mean()),
                    np.full_like(b,np.abs(now).mean()),best_margin-best_margin.mean(),freq*load,best_margin*load,b*best_margin))
                score=((x-mu)/sd)@w+intercept
                selected=candidate&(score>rule["threshold"])
                assert rec["candidate_bits"]==np.flatnonzero(candidate).tolist()
                assert np.allclose(rec["candidate_scores"],score[candidate],rtol=0,atol=1e-12)
                assert rec["selected_bits"]==np.flatnonzero(selected).tolist()
                output=raw^selected
                assert np.array_equal(output,arms["guard"][i]) and rec["guarded_bits"]==output.astype(int).tolist()
                assert rec["target_blind"] and not rec["extra_trajectory_computation"]
                assert rec["metrics"]["n_steps"]==rec["nominal_steps"]
                assert rec["metrics"]["cam_bitguard_candidate_bits"]==int(candidate.sum())
                assert rec["metrics"]["cam_bitguard_selected_bits"]==int(selected.sum())
                totals["candidate_bits"]+=int(candidate.sum());totals["selected_bits"]+=int(selected.sum())
                if i<n:
                    wrong=raw!=bank[i]
                    totals["known_corrected"]+=int((wrong&selected).sum());totals["known_damaged"]+=int((~wrong&selected).sum())
            for key,output in arms.items():
                m=metrics.setdefault(key,{k:0 for k in ("known_bits","correct_known_bits","known_count","exact_known_patterns","unknown_count","unknown_false_admitted","known_unique_correct_admitted")})
                eq=output[:n]==bank
                sim=(output[:,None,:]==bank[None,:,:]).mean(-1);best=sim.max(1);unique=(sim==best[:,None]).sum(1)==1
                admitted=best>=.95
                m["known_bits"]+=eq.size;m["correct_known_bits"]+=int(eq.sum());m["known_count"]+=n;m["exact_known_patterns"]+=int(eq.all(1).sum())
                m["unknown_count"]+=len(output)-n;m["unknown_false_admitted"]+=int(admitted[n:].sum())
                m["known_unique_correct_admitted"]+=int((admitted[:n]&unique[:n]&(sim[:n].argmax(1)==np.arange(n))).sum())
        assert totals["known_corrected"]-totals["known_damaged"]==metrics["guard"]["correct_known_bits"]-metrics["cue"]["correct_known_bits"]
        for key,m in metrics.items():
            assert all(value["aggregate"][key][k]==v for k,v in m.items())
            m["accuracy"]=m["correct_known_bits"]/m["known_bits"]
        result[name]=dict(totals=totals,metrics=metrics)
    return dict(status="AUDITED_ACTUAL_NATIVE_CA3_CUE_BITGUARD",source_sha256=data["source_sha256"],cohorts=result,
                G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();result=audit(json.loads(a.input.read_text()))
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
