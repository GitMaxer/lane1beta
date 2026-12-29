"""Independent native multimodal scores, dev selection and held source outcomes."""
import argparse,gzip,hashlib,json
from pathlib import Path
import math
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256

def _rank(rows,weights):
    return sorted(((eid,math.fsum(v*w for v,w in zip(x,weights,strict=True))) for eid,x in rows),key=lambda q:(-q[1],q[0]))

def _choose(ranks,th,margin):
    if len(ranks)<2:return None
    (eid,a),(_,b)=ranks[:2]
    return eid if a>=th and a>b and a-b>=margin else None

def _scores(bank,w):
    out=[]
    for key in ("input","ec","dg","ca3"):
        arr=np.array([r[key] for r in bank],dtype=np.float64);q=np.array(w[key],dtype=np.float64)
        if key in ("input","ec"):
            denom=np.linalg.norm(arr,axis=1)*np.linalg.norm(q)
            values=np.divide(arr@q,denom,out=np.full(len(arr),-1.),where=denom>0).clip(-1,1)
        else:
            a=arr>0;b=q>0;union=np.count_nonzero(a|b,axis=1);intersection=np.count_nonzero(a&b,axis=1)
            values=np.divide(2.*intersection,union,out=np.zeros(len(arr)),where=union>0)-1.
        out.append(values)
    return np.stack(out,axis=1)

def verify_fixture(f,policies=None):
    bank=f["bank"];ids=[r["eid"] for r in bank];assert ids==[r["eid"] for r in f["writes"]]
    assert len(set(ids))==f["load"]==len(bank)
    writer={r["eid"]:r["writer_bits"] for r in bank}
    for b,w in zip(bank,f["writes"],strict=True):
        assert data_sha256(torch.tensor(b["input"],dtype=torch.float32))==w["input_sha256"]
        assert data_sha256(torch.tensor(b["ca3"],dtype=torch.float32).reshape(1,-1))==w["ca3_writer_sha256"]
    max_error=0.;counter={}
    for p in f["panels"]:
        assert len(p["labels"])==f["load"]+f["load"]//4
        expected=[ids[i] if i<len(ids) else None for i in p["order"]];assert expected==p["labels"]
        assert sorted(p["order"])==list(range(len(expected)))
        for mode,a in p["arms"].items():
            assert a["physical_ticks"]==len(expected)==len(a["rows"])
            s=counter.setdefault((mode,p["noise"]),dict(known=0,unknown=0,correct=0,wrong=0,known_abstention=0,unknown_admitted=0,unknown_abstention=0))
            for i,(label,r) in enumerate(zip(expected,a["rows"],strict=True)):
                assert r["actual_output_sha256"]==r["output_sha256"] and r["target_blind"] and r["eligible_ids"]==ids and not r["rejected"]
                assert r["dht"] is None
                if "modalities" in r:
                    recorded=r["modalities"];assert [x[0] for x in recorded]==ids
                    w=r["modal_witness"];assert data_sha256(torch.tensor(w["input"],dtype=torch.float32))==r["input_sha256"]
                    observed=_scores(bank,w);error=float(np.max(np.abs(observed-np.asarray([x[1] for x in recorded]))))
                    max_error=max(max_error,error);assert error<2e-6
                    if mode=="observe":
                        assert r["chosen_eid"] is None and r["source"]=="native"
                    else:
                        policy=policies[mode];ranked=_rank(recorded,policy["modal_weights"])
                        assert [list(x) for x in ranked]==r["ranks"]["modal_fusion"]
                        assert r["chosen_eid"]==_choose(ranked,policy["threshold"],policy["margin"])
                else:
                    # Raw baseline shares the same actual raw input; use
                    # the witnessed input from the matched calibrated arm.
                    w=p["arms"]["raw_cal"]["rows"][i]["modal_witness"]
                    assert data_sha256(torch.tensor(w["input"],dtype=torch.float32))==r["input_sha256"]
                    vals=_scores(bank,w)[:,0]
                    ranked=r["ranks"]["raw_scan_only"]
                    assert {eid for eid,_ in ranked}==set(ids)
                    assert max(abs(vals[ids.index(eid)]-v) for eid,v in ranked)<2e-6
                    assert r["chosen_eid"]==_choose(ranked,.75,.2)
                eid=r["chosen_eid"]
                if eid is not None:assert r["returned_bits"]==writer[eid] and r["source"]=="attested_sensory_episode"
                elif mode!="observe":assert r["returned_bits"]==r["raw_bits"] and r["source"]=="centered_cue"
                else:assert r["returned_bits"]==r["native_bits"]
                assert data_sha256(torch.tensor(r["returned_bits"],dtype=torch.float32).reshape(1,-1))==r["output_sha256"]
                if label is None:
                    s["unknown"]+=1;s["unknown_admitted" if eid is not None else "unknown_abstention"]+=1
                else:s["known"]+=1;s["correct" if eid==label else "known_abstention" if eid is None else "wrong"]+=1
    return max_error,counter

def calibration(raw):
    obs=[(label,r["modalities"]) for f in raw["development"] for p in f["panels"] for label,r in zip(p["labels"],p["arms"]["observe"]["rows"],strict=True)]
    result={}
    for mode in ("raw","fusion"):
        rows=raw["calibration"][mode+"_trials"];rank_cache={}
        for t in rows:
            weights=tuple(t["weights"])
            if weights not in rank_cache:
                ranked=[_rank(modal,weights) for _,modal in obs]
                labels=np.asarray([-1 if label is None else label for label,_ in obs])
                ids=np.asarray([r[0][0] for r in ranked]);scores=np.asarray([r[0][1] for r in ranked]);gaps=np.asarray([r[0][1]-r[1][1] for r in ranked])
                rank_cache[weights]=(labels,ids,scores,gaps)
            labels,ids,scores,gaps=rank_cache[weights]
            choose=(scores>=t["threshold"])&(gaps>0)&(gaps>=t["margin"])
            check=dict(correct=int(np.count_nonzero(choose&(labels==ids))),wrong=int(np.count_nonzero(choose&(labels>=0)&(labels!=ids))),
                unknown=int(np.count_nonzero(choose&(labels<0))),known_abstention=int(np.count_nonzero(~choose&(labels>=0))),unknown_abstention=int(np.count_nonzero(~choose&(labels<0))))
            assert all(t[k]==x for k,x in check.items())
        feasible=[r for r in rows if r["wrong"]==r["unknown"]==0]
        best=max(feasible,key=lambda r:(r["correct"],r["threshold"],r["margin"],r["weights"][0]))
        assert best==raw["calibration"][mode+"_best"]
        policy=raw["policies"]["raw_cal" if mode=="raw" else "fusion"]
        assert policy["threshold"]==best["threshold"] and policy["margin"]==best["margin"] and policy["modal_weights"]==best["weights"]
        result[mode]=dict(best=best,trials=len(rows),feasible=len(feasible))
    return result

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SENSORY_MODAL_FUSION" and not raw["G3_tested"] and not raw["release_permitted"]
    assert set(raw["development_seeds"]).isdisjoint(raw["reserve_seeds"])
    assert {f["seed"] for f in raw["development"]}==set(raw["development_seeds"]) and {f["seed"] for f in raw["held"]}==set(raw["reserve_seeds"])
    maximum=0.;totals={}
    for f in raw["development"]:
        error,_=verify_fixture(f);maximum=max(maximum,error)
    selected=calibration(raw)
    for f in raw["held"]:
        error,counters=verify_fixture(f,raw["policies"]);maximum=max(maximum,error)
        for (m,noise),counts in counters.items():
            k=(m,f["scenario"],noise);dst=totals.setdefault(k,{x:0 for x in counts})
            for x,v in counts.items():dst[x]+=v
    summary=[dict(mode=k[0],scenario=k[1],noise=k[2],**v) for k,v in sorted(totals.items())]
    assert summary==raw["summary"]
    return dict(calibration=selected,summary=summary,max_independent_modal_error=maximum,
        training_writes=sum(f["load"] for f in raw["development"]+raw["held"]),
        dev_read_ticks=sum(p["arms"]["observe"]["physical_ticks"] for f in raw["development"] for p in f["panels"]),
        held_read_ticks=sum(a["physical_ticks"] for f in raw["held"] for p in f["panels"] for a in p["arms"].values()))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());result=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SENSORY_MODAL_FUSION_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),**result),f,indent=2,allow_nan=False)
    print(result,flush=True)
if __name__=="__main__":main()
