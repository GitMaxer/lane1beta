"""Independent actual DG update, protected scores, native replay and held audit."""
from __future__ import annotations
import argparse,copy,gzip,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_observation_curriculum_audit import tally,writer_replay

MODES=("native","free","protected","random_subspace","wrong_protected")


def audit_writes(f,mode):
    a=f["arms"][mode];rows=a["dg_receipts"];native=a["receipts"];start=f["start"];stop=f["stop"]
    W=torch.tensor(f["initial_W"],dtype=torch.float32);threshold=torch.tensor(f["thresholds"],dtype=torch.float32)
    assert a["n_stored"]==a["final_tick"]==len(rows)==len(native)==len(f["train_inputs"])
    prefix=torch.tensor([r["ec"] for r in rows[:start]],dtype=torch.float64)
    Q=torch.tensor(rows[start-1]["basis"],dtype=torch.float64)
    rank=rows[start-1]["basis_rank"]
    assert Q.shape==(f["width"],rank) and torch.allclose(Q.T@Q,torch.eye(rank,dtype=torch.float64),atol=1e-10,rtol=0.)
    # Independently compute numerical rank with NumPy and test span.
    sv=np.linalg.svd(prefix.numpy(),compute_uv=False)
    assert rank==int(np.count_nonzero(sv>max(1e-10,sv[0]*1e-9)))
    if mode!="random_subspace":assert float((prefix-prefix@Q@Q.T).abs().max())<1e-8
    target_sets=[tuple(r["dg"]) for r in rows[:start]]
    valid={i for i,v in enumerate(target_sets) if target_sets.count(v)==1}
    eligible=sorted(set(f["labels"][start:stop])&valid)
    wrong={i:eligible[(j+1)%len(eligible)] for j,i in enumerate(eligible)} if len(eligible)>1 else {}
    count=0;mass=0.;drift=0.;gap_increase=0.;history=[];reason_count=Counter()
    for t,(r,n,x,label) in enumerate(zip(rows,native,f["train_inputs"],f["labels"],strict=True)):
        assert r["tick"]==n["tick"]==t+1 and r["family"]==n["family"]==label
        assert data_sha256(torch.tensor(x,dtype=torch.float32))==n["input_sha256"]
        assert r["writer_code_sha256"]==n["code_sha256"] and r["pre_W_sha256"]==data_sha256(W)
        ec=torch.tensor(r["ec"],dtype=torch.float32)
        assert data_sha256(ec)==r["ec_sha256"]
        # Native matmul and top-k, which is not the independent rank metric.
        scores=(ec[None,:]@W.T-threshold[None,:]).flatten()
        k=len(r["dg"]);win=tuple(sorted(scores.topk(k).indices.tolist()))
        assert win==tuple(r["dg"])
        proposed="outside_curriculum"
        if start<=t<stop:proposed="ambiguous_canonical" if label not in valid else "no_distinct_control" if label not in wrong else "eligible"
        assert r["reason"]==proposed;reason_count[proposed]+=1
        if proposed=="eligible" and mode!="native":
            target=target_sets[wrong[label] if mode=="wrong_protected" else label]
            assert tuple(r["target"])==target
            # Reconstruct independently: sorted explicit rank endpoints.
            p=sorted(target,key=lambda i:(float(scores[i]),i))[0]
            nidx=sorted(set(range(len(scores)))-set(target),key=lambda i:(-float(scores[i]),i))[0]
            detail=r["update"]
            assert p==detail["positive"] and nidx==detail["negative"]
            gap=float(scores[p]-scores[nidx]);assert gap==detail["pre_gap"]
            d=ec.double()
            if mode!="free":d=d-Q@(Q.T@d)
            norm=float(d.norm());proj=float(ec.double()@d)
            step=0. if gap>=.25 or norm<1e-10 or proj<=1e-10 else min(.2/norm,(.25-gap)/(2*proj))
            delta=(d*step).float()
            assert abs(step-detail["step"])<1e-12 and delta.tolist()==detail["delta"],(f["seed"],f["width"],f["scenario"],mode,t,step,detail["step"],float((delta-torch.tensor(detail["delta"])).abs().max()))
            assert float(delta.double().norm())==detail["row_norm"]
            updated=W.clone();updated[p]+=delta;updated[nidx]-=delta;W=updated
            post=(ec[None,:]@W.T-threshold[None,:]).flatten()
            assert float(post[p]-post[nidx])==detail["post_pair_gap"]
            m=float(((W.double()-torch.tensor(f["initial_W"],dtype=torch.float64))@prefix.T).abs().max())
            assert abs(m-r["prefix_score_drift"])<1e-12
            if mode in ("protected","wrong_protected"):assert m<=2e-5
            drift=max(drift,m);mass+=detail["row_norm"];count+=detail["row_norm"]>0
            gap_increase+=detail["post_pair_gap"]-gap
        else:assert r["update"] is None
        assert r["post_W_sha256"]==data_sha256(W)
        history.append(W.clone())
    writer_replay(native,f["train_inputs"],f["capacity"])
    return dict(training_ticks=len(rows),nonzero_updates=count,row_norm_sum=mass,max_prefix_score_drift=drift,
                sum_pair_gap_increase=gap_increase,basis_rank=rank,reasons=dict(reason_count)),history


def fixture(f,policies,metrics):
    anchors=f["anchors"];width=len(anchors[0]["writer_code"])
    bank=[int.from_bytes(np.packbits(np.asarray(r["writer_code"])>0).tobytes(),"big") for r in anchors]
    cells=[r["concept"] for r in anchors];dg_bank=[set(r["dg"]) for r in anchors]
    hashes=[data_sha256(torch.tensor(v["input"],dtype=torch.float32)) for v in f["panel"]]
    trained={data_sha256(torch.tensor(v,dtype=torch.float32)) for v in f["train_inputs"]}
    assert all(pin not in trained for q,pin in zip(f["panel"],hashes) if q["noise"]>0)
    audit={m:audit_writes(f,m)[0] for m in MODES}
    read_ticks=0;ablation_ticks=0
    def read(mode,stage,receipt):
        nonlocal read_ticks,ablation_ticks
        assert len(receipt["rows"])==receipt["physical_ticks"]==len(f["panel"])
        if stage=="ablation":ablation_ticks+=len(f["panel"])
        else:read_ticks+=len(f["panel"])
        for t,(q,r,pin) in enumerate(zip(f["panel"],receipt["rows"],hashes,strict=True)):
            assert r["tick"]==receipt["start_tick"]+t+1 and r["input_sha256"]==pin
            dg=set(r["dg_indices"]);overlap=[len(dg&v) for v in dg_bank];order=sorted(range(len(overlap)),key=lambda i:(-overlap[i],i))
            a,b=order[:2];rank=[a if overlap[a]>overlap[b] else -1,overlap[a],overlap[a]-overlap[b]]
            assert r["dg"]==rank
            if stage=="ablation":
                assert r["dg_indices"]==f["arms"]["native"]["retention"]["rows"][t]["dg_indices"]
                assert r["raw_bits"]==f["arms"]["native"]["retention"]["rows"][t]["raw_bits"]
            values=tally(r,q["label"],width,bank,cells);values["dg"]=(rank,None)
            for channel,(rank,bitacc) in values.items():
                label=q["label"];top,score,gap=rank
                p=policies[channel if channel in ("concept","dg") else "ca3"]["best"]
                a=top>=0 and gap>0;b=a and score>=p["threshold"] and gap>=p["margin"]
                group="novel" if label<0 else "old" if label<8 else "new"
                for noise in (None,q["noise"]):
                    k=(f["seed"],f["width"],f["scenario"],mode,stage,channel,group,noise)
                    v=metrics[k];v["n"]+=1
                    for prefix,take in (("u",a),("g",b)):
                        outcome=("unknown" if take else "unknown_abstain") if label<0 else ("correct" if label==top else "wrong") if take else "abstain"
                        v[prefix+"_"+outcome]+=1
                    if bitacc is not None:v["bit_matches"]+=round(bitacc*width);v["bit_total"]+=width
                    if channel=="dg" and label>=0:
                        v["dg_overlap"]+=len(dg&dg_bank[label]);v["dg_possible"]+=len(dg_bank[label])
    read("common","baseline",f["baseline"])
    assert f["baseline"]["start_tick"]==f["start"]
    for mode in MODES:
        arm=f["arms"][mode]
        assert arm["post"]["start_tick"]==f["stop"] and arm["retention"]["start_tick"]==len(f["train_inputs"])
        read(mode,"post",arm["post"]);read(mode,"retention",arm["retention"])
        if "ablation" in arm:read(mode,"ablation",arm["ablation"])
    return dict(seed=f["seed"],width=f["width"],scenario=f["scenario"],arms=audit,read_ticks=read_ticks,ablation_ticks=ablation_ticks)


def physical_replay(f):
    cfg=HippocampusCfg(n_ec=f["width"],n_dg=128,n_ca3=128,ca3_steps=6);count=0
    for mode in MODES:
        _,history=audit_writes(f,mode)
        h=Hippocampus(cfg,seed=f["seed"]);arm=f["arms"][mode]
        assert data_sha256(h.w_ec_dg)==data_sha256(torch.tensor(f["initial_W"],dtype=torch.float32))
        for t,(x,r,d,W) in enumerate(zip(f["train_inputs"],arm["receipts"],arm["dg_receipts"],history,strict=True),1):
            h.reset_ca3_sequence();o=h.step(torch.tensor(x,dtype=torch.float32),ach=.8,adenosine=0.,learn=True)
            assert data_sha256(h.w_ca3)==r["after_auto_sha256"] and h.last_winner_concept_idx==r["concept"]
            assert data_sha256(o.dg)==d["dg_sha256"] and data_sha256(o.ec_gated.flatten())==d["ec_sha256"]
            h.w_ec_dg.copy_(W);count+=1
            if t in (f["stop"],len(f["train_inputs"])):
                panel=arm["post" if t==f["stop"] else "retention"];c=copy.deepcopy(h)
                for q,row in zip(f["panel"],panel["rows"],strict=True):
                    out=c.step(torch.tensor(q["input"],dtype=torch.float32),ach=.8,adenosine=0.,learn=False)
                    assert data_sha256(out.ca3)==row["actual_ca3_sha256"] and tuple(out.dg.flatten().nonzero().flatten().tolist())==tuple(row["dg_indices"])
                    count+=1
    return count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True);p.add_argument("--raw",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with gzip.open(a.raw,"rt") as s:raw=json.load(s)
    with gzip.open(a.prior_dev,"rt") as s:dev=json.load(s)
    assert runtime_source_sha256()==raw["source_sha256"]
    assert hashlib.sha256(a.prior_dev.read_bytes()).hexdigest()==raw["prior_dev_sha256"]
    assert raw["policies"]["dg"]=={"best":{"threshold":2,"margin":1}}
    assert {k:v for k,v in raw["policies"].items() if k!="dg"}==dev["policies"]
    metrics=defaultdict(Counter)
    audits=[fixture(f,raw["policies"],metrics) for f in raw["held"]]
    combined=defaultdict(Counter)
    for k,v in metrics.items():combined[k[3:]].update(v)
    for row in raw["summary"]:
        v=combined[(row["mode"],row["stage"],row["channel"],row["group"],row["noise"])]
        assert v["n"]==row["n"]
        for key,prefix in (("guarded","g"),("unguarded","u")):
            assert all(v[prefix+"_"+field]==val for field,val in row[key].items())
    result=dict(source_sha256=raw["source_sha256"],raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),
                fixtures=audits,native_independent_replay_ticks=physical_replay(raw["held"][0]),
                metrics=[dict(seed=k[0],width=k[1],scenario=k[2],mode=k[3],stage=k[4],channel=k[5],group=k[6],noise=k[7],**v) for k,v in metrics.items()],
                aggregate=[dict(mode=k[0],stage=k[1],channel=k[2],group=k[3],noise=k[4],**v) for k,v in combined.items()])
    with a.out.open("x") as s:json.dump(result,s,separators=(",",":"),allow_nan=False)
    print("AUDIT",sum(x["training_ticks"] for f in audits for x in f["arms"].values()),"arm training ticks",
        sum(f["read_ticks"] for f in audits),"primary reads",sum(f["ablation_ticks"] for f in audits),"ablation reads",
        result["native_independent_replay_ticks"],"independent replay ticks")
if __name__=="__main__":main()
