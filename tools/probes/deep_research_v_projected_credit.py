#!/usr/bin/env python3
"""V23 actual new native exposure panel, equal-state projected credit arms."""
from __future__ import annotations
import argparse,csv,json,math,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_cascading_credit import tournament,AGES,HORIZON,metrics
from ziwago.research.cascading_credit import fit_age_readout
from ziwago.research.projected_credit import fit_presynaptic_basis,dct_basis,ProjectedCreditBank
from ziwago.organism.trainer_handoff import data_sha256


def compact_features(row,basis,mode,*,implicit_identity=False):
    bank=ProjectedCreditBank(basis,row["target"].shape[0],mode=mode,implicit_identity=implicit_identity)
    for event in row["events"]:
        bank.update(event["tick"],torch.tensor(event["increment"],dtype=torch.float64))
    bank.update(HORIZON)
    features=bank.decode_channels(row["mask"]).double()
    return features,bank.bytes()


def compare(train_seeds,test_seeds,train_families,test_families):
    if (set(train_seeds)&set(test_seeds) or len(set(train_seeds))!=len(train_seeds)
            or len(set(test_seeds))!=len(test_seeds)):raise ValueError("disjoint seeds required")
    def capture(seeds,n):
        return [tournament(s,f,a,regime) for s in seeds for f in range(n) for a in AGES for regime in ("separated","adjacent")]
    train=capture(train_seeds,train_families);test=capture(test_seeds,test_families)
    events=[torch.tensor(e["increment"],dtype=torch.float64) for r in train for e in r["events"]]
    all_basis,spectrum=fit_presynaptic_basis(events,8)
    bases={}
    for rank in (1,2,4,8):
        bases[f"pca{rank}"]=all_basis[:,:rank].contiguous()
        bases[f"dct{rank}"]=dct_basis(8,rank)
    # Common actual exposure; fit each arm separately on identical
    # calibration trajectories. Native and full FP64 cascade retained.
    cfg={f"{kind}:{mode}":(basis,mode) for kind,basis in bases.items() for mode in ("cascade","parallel")}
    cfg["full_fp32:cascade"]=(torch.eye(8),"cascade")
    cfg["full_fp32:parallel"]=(torch.eye(8),"parallel")
    # Identity basis needs no stored tensor: count zero static basis bytes.
    arms=list(cfg)+["native_fit","full_fp64_cascade","full_fp64_parallel"]
    calibrations={};rows=[]
    for arm in arms:
        def features(r):
            if arm=="native_fit":return r["state"]["native_fit"],dict(dynamic=256,basis=0)
            if arm.startswith("full_fp64"):
                return r["state"][arm.split("_")[-1]],dict(dynamic=2560,basis=0)
            x,b=compact_features(r,*cfg[arm],implicit_identity=arm.startswith("full_fp32"))
            return x,b
        examples=[(r["age"],features(r)[0],r["target"]) for r in train]
        model=fit_age_readout(examples,relative_weighting=True)
        # Quantize fitted coefficient to FP32 for projected banks, then
        # evaluate the actual persisted precision (decode in FP64 for
        # metrics only). Native baseline also uses FP32 stored coefficients.
        coeffs=model.coeffs if arm.startswith("full_fp64") else model.coeffs.float()
        calibrations[arm]=dict(ages=model.ages,coefficients=coeffs.tolist(),coefficient_bytes=coeffs.numel()*coeffs.element_size())
        for r in test:
            x,b=features(r)
            pred=torch.einsum("i,i...->...",coeffs[model.ages.index(r["age"])].double(),x)
            total=sum(b.values())+calibrations[arm]["coefficient_bytes"]
            rows.append(dict(seed=r["seed"],family=r["family"],age=r["age"],regime=r["regime"],
                             arm=arm,dynamic_bytes=b["dynamic"],basis_bytes=b["basis"],total_tensor_bytes=total,
                             **metrics(pred,r["target"],r["mask"])))
    grouped={}
    for arm in arms:
        for regime in ("separated","adjacent"):
            rr=[r for r in rows if r["arm"]==arm and r["regime"]==regime]
            grouped[f"{arm}:{regime}"]=dict(n=len(rr),dynamic_bytes=rr[0]["dynamic_bytes"],
                 basis_bytes=rr[0]["basis_bytes"],total_tensor_bytes=rr[0]["total_tensor_bytes"],
                 **{k:sum(r[k] for r in rr)/len(rr) for k in ("relative_error","cosine","off_target_norm","masked_norm")})
    receipts=[]
    for split,data in (("train",train),("heldout",test)):
        for r in data:
            receipts.append({k:v for k,v in r.items() if k not in ("target","state","mask")}|
                            {"split":split,"mask":r["mask"].tolist(),"target_sha256":data_sha256(r["target"])})
    summary=dict(train_seeds=train_seeds,test_seeds=test_seeds,train_trajectories=len(train),heldout_trajectories=len(test),
        actual_native_events=sum(r["neuron_steps"] for r in receipts),synaptic_ticks=sum(r["synaptic_ticks"] for r in receipts),
        native_reward_calls=sum(r["native_reward_calls"] for r in receipts),eventless_increments=sum(r["eventless"] for r in receipts),
        spectrum=spectrum.tolist(),bases={k:v.tolist() for k,v in bases.items()},calibration=calibrations,metrics=grouped,
        release_permitted=False)
    return summary,rows,receipts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-seeds",type=int,nargs="+",default=[571,577,587])
    p.add_argument("--test-seeds",type=int,nargs="+",default=[593,599,601])
    p.add_argument("--train-families",type=int,default=5)
    p.add_argument("--test-families",type=int,default=4)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    if min(a.train_families,a.test_families)<1:p.error("positive family count")
    torch.set_num_threads(1)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    summary,rows,receipts=compare(a.train_seeds,a.test_seeds,a.train_families,a.test_families)
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    with (d/"holdout.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    with (d/"native_receipts.jsonl").open("w") as f:
        for r in receipts:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print("events",summary["actual_native_events"],"ticks",summary["synaptic_ticks"],"heldout",summary["heldout_trajectories"])
    for arm,metrics_ in summary["metrics"].items():
        if arm.endswith(":separated"):print(arm,metrics_["total_tensor_bytes"],metrics_["relative_error"],metrics_["cosine"])
if __name__=="__main__":main()
