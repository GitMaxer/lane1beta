"""Independent actual source, conflict, native matrix and held read audit."""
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

MODES=("native","bipolar","continuous","centered","self_continuous","wrong_continuous")


def manifest_audit(f):
    m=f["manifest"]
    plan=dict(**m);plan["rows"]=tuple(m["rows"]);plan["entries"]=tuple(m["entries"]);plan["families"]=tuple(m["families"])
    assert data_sha256(plan)==f["manifest_sha256"]
    start,stop=f["start"],f["stop"]
    rows=m["rows"];labels=m["families"]
    assert m["start"]==start and m["stop"]==stop and labels[:start]==list(range(start))
    by=defaultdict(set)
    for i,(r,label,x,w) in enumerate(zip(rows,labels,f["train_inputs"],f["manifest_native"],strict=True)):
        assert r["tick"]==w["tick"]==i+1
        assert data_sha256(torch.tensor(x,dtype=torch.float32))==r["input_sha256"]==w["input_sha256"]
        raw=torch.tensor(r["raw"],dtype=torch.float32)
        code=torch.where(raw>=raw.mean(),1.,-1.)
        assert data_sha256(raw)==r["raw_sha256"] and data_sha256(code)==r["code_sha256"]==w["code_sha256"]
        assert code.int().tolist()==r["writer_code"]==w["writer_code"]
        by[r["code_sha256"]].add(label)
    targets=[i for i in sorted(set(labels[start:stop])) if i<start and len(by[rows[i]["code_sha256"]])==1]
    wrong={i:targets[(j+1)%len(targets)] for j,i in enumerate(targets)} if len(targets)>=2 else {}
    reasons=Counter()
    for i,(r,e,label) in enumerate(zip(rows,m["entries"],labels,strict=True)):
        if not start<=i<stop:reason="outside_curriculum"
        elif label>=start:reason="unknown_target"
        elif len(by[rows[label]["code_sha256"]])!=1:reason="conflicting_canonical"
        elif len(by[r["code_sha256"]])!=1:reason="conflicting_source"
        elif label not in wrong:reason="no_distinct_control"
        else:reason="paired"
        assert e["reason"]==reason and e["family"]==label
        assert e["canonical_index"]==(label if reason=="paired" else None)
        assert e["wrong_index"]==(wrong[label] if reason=="paired" else None)
        assert all(e[k]==r[k] for k in ("tick","input_sha256","code_sha256","raw_sha256"))
        reasons[reason]+=1
    writer_replay(f["manifest_native"],f["train_inputs"],f["capacity"])
    return reasons


def make_delta(r,e,mode,manifest):
    raw=torch.tensor(r["raw"],dtype=torch.float32);code=torch.tensor(r["writer_code"],dtype=torch.float32)
    target=code if mode.startswith("self_") else torch.tensor(manifest["rows"][e["wrong_index"] if mode.startswith("wrong_") else e["canonical_index"]]["writer_code"],dtype=torch.float32)
    q=code if mode=="bipolar" else (raw-raw.mean() if mode.endswith("centered") else raw)
    if mode!="bipolar":q=q*(math.sqrt(len(q))/float(q.double().norm()))
    delta=target[:,None]*q[None,:]/len(q)
    delta.fill_diagonal_(0.)
    return delta,target


def audit_arm(f,mode):
    a=f["arms"][mode];m=f["manifest"];width=len(m["rows"][0]["writer_code"])
    W=torch.zeros(width,width);deltas=0;mass=0.;change=0
    history=[]
    for i,(r,e,w,b,p) in enumerate(zip(m["rows"],m["entries"],a["receipts"],a["association_receipts"],f["manifest_native"],strict=True)):
        assert w["tick"]==b["tick"]==i+1
        assert all(w[k]==p[k] for k in ("input_sha256","code_sha256","pre_auto_sha256","decayed_auto_sha256","delta_sha256","after_auto_sha256","pre_seq_sha256"))
        assert all(b[k]==e[k] for k in ("tick","reason","family","input_sha256","raw_sha256","code_sha256","canonical_index","wrong_index"))
        before=data_sha256(W)
        assert b["pre_assoc_sha256"]==w["pre_assoc_sha256"]==before
        if mode!="native" and e["reason"]=="paired":
            delta,target=make_delta(r,e,mode,m)
            assert data_sha256(delta)==b["delta_sha256"] and data_sha256(target)==b["target_code_sha256"]
            W=(W+delta).clamp(-1.,1.)
            deltas+=1;mass+=float(delta.norm())
            assert abs(float(delta.norm())-b["delta_norm"])<1e-8
        else:assert b["delta_sha256"] is None and b["target_code_sha256"] is None
        assert data_sha256(W)==b["post_assoc_sha256"]
        change+=before!=b["post_assoc_sha256"]
        history.append(W.clone())
    assert a["n_stored"]==a["final_tick"]==len(history)
    return dict(training_ticks=len(history),association_updates=deltas,association_matrix_changes=change,delta_norm_sum=mass),history


def fixture(f,policies,metrics,*,modes=MODES):
    reasons=manifest_audit(f)
    anchors=f["anchors"];width=len(anchors[0]["writer_code"])
    bank=[int.from_bytes(np.packbits(np.asarray(r["writer_code"])>0).tobytes(),"big") for r in anchors]
    cells=[r["concept"] for r in anchors]
    hashes=[data_sha256(torch.tensor(v["input"],dtype=torch.float32)) for v in f["panel"]]
    trained={data_sha256(torch.tensor(v,dtype=torch.float32)) for v in f["train_inputs"]}
    assert all(pin not in trained for q,pin in zip(f["panel"],hashes) if q["noise"]>0)
    audit={m:audit_arm(f,m)[0] for m in modes}
    for mode in modes[1:]:assert audit[mode]["association_updates"]==reasons["paired"]
    raw_witness={}
    read_ticks=0;ablation_ticks=0
    def read(mode,stage,receipt):
        nonlocal read_ticks,ablation_ticks
        assert len(receipt["rows"])==receipt["physical_ticks"]==len(f["panel"])
        if stage=="ablation":ablation_ticks+=len(f["panel"])
        else:read_ticks+=len(f["panel"])
        for t,(q,r,pin) in enumerate(zip(f["panel"],receipt["rows"],hashes,strict=True)):
            assert r["tick"]==receipt["start_tick"]+t+1 and r["input_sha256"]==pin
            raw=raw_witness.setdefault(t,r["raw_bits"])
            assert r["raw_bits"]==raw
            if stage=="ablation":
                assert r["actual_ca3_sha256"]==f["arms"]["native"]["retention"]["rows"][t]["actual_ca3_sha256"]
            for channel,(rank,bitacc) in tally(r,q["label"],width,bank,cells).items():
                label=q["label"];top,score,gap=rank
                p=policies[channel if channel=="concept" else "ca3"]["best"]
                a=top>=0 and gap>0;b=a and score>=p["threshold"] and gap>=p["margin"]
                group="novel" if label<0 else "old" if label<8 else "new"
                for noise in (None,q["noise"]):
                    k=(f["seed"],f["width"],f["scenario"],mode,stage,channel,group,noise)
                    v=metrics[k];v["n"]+=1
                    for prefix,take in (("u",a),("g",b)):
                        outcome=("unknown" if take else "unknown_abstain") if label<0 else ("correct" if label==top else "wrong") if take else "abstain"
                        v[prefix+"_"+outcome]+=1
                    if bitacc is not None:v["bit_matches"]+=round(bitacc*width);v["bit_total"]+=width
    read("common","baseline",f["baseline"])
    assert f["baseline"]["start_tick"]==f["start"]
    for mode in modes:
        arm=f["arms"][mode]
        assert arm["post"]["start_tick"]==f["stop"] and arm["retention"]["start_tick"]==len(f["train_inputs"])
        read(mode,"post",arm["post"]);read(mode,"retention",arm["retention"])
        if "ablation" in arm:read(mode,"ablation",arm["ablation"])
    return dict(seed=f["seed"],width=f["width"],scenario=f["scenario"],manifest_ticks=len(f["train_inputs"]),
                train_reasons=dict(reasons),arms=audit,read_ticks=read_ticks,ablation_ticks=ablation_ticks)


def physical_replay(f,*,modes=MODES):
    """Actual unscoped native replay, independently reconstructed association."""
    cfg=HippocampusCfg(n_ec=f["width"],n_dg=128,n_ca3=128,ca3_steps=6)
    count=0
    for mode in modes:
        _,history=audit_arm(f,mode)
        h=Hippocampus(cfg,seed=f["seed"]);arm=f["arms"][mode]
        for t,(x,r,W) in enumerate(zip(f["train_inputs"],arm["receipts"],history,strict=True),1):
            h.reset_ca3_sequence();o=h.step(torch.tensor(x,dtype=torch.float32),ach=.8,adenosine=0.,learn=True)
            assert data_sha256(h.w_ca3)==r["after_auto_sha256"] and h.last_winner_concept_idx==r["concept"]
            raw=(torch.relu(h.dg_to_ca3_sparse(o.dg))*(.5+.5*float(torch.tensor(.8)))).flatten()
            assert data_sha256(raw)==f["manifest"]["rows"][t-1]["raw_sha256"]
            h.w_ca3_assoc.copy_(W);count+=1
            if t in (f["stop"],len(f["train_inputs"])):
                panel=arm["post" if t==f["stop"] else "retention"]
                c=copy.deepcopy(h)
                for q,row in zip(f["panel"],panel["rows"],strict=True):
                    out=c.step(torch.tensor(q["input"],dtype=torch.float32),ach=.8,adenosine=0.,learn=False)
                    assert data_sha256(out.ca3)==row["actual_ca3_sha256"] and c.last_winner_concept_idx==row["concept"]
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
    assert raw["policies"]==dev["policies"]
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
    print("AUDIT",sum(x["training_ticks"] for f in audits for x in f["arms"].values()),"actual arm training ticks",
        sum(f["manifest_ticks"] for f in audits),"shared manifest ticks",sum(f["read_ticks"] for f in audits),"primary reads",
        sum(f["ablation_ticks"] for f in audits),"ablation reads",result["native_independent_replay_ticks"],"independent replay ticks")

if __name__=="__main__":main()
