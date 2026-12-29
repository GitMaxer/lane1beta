"""Independent actual EC phase basis, native writer and held read audit."""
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

MODES=("native","learned","random","isotropic","full")


def normalization(x):
    return (x/x.square().mean(-1,keepdim=True).sqrt()).double()


def fit_audit(f,mode,initial):
    receipt=f["arms"][mode]["fit"];W=initial.w_in_ec
    X=torch.tensor(f["centers"][:f["start"]],dtype=torch.float32)
    Z=torch.tensor([r["input"] for r in f["exposure_inputs"]],dtype=torch.float32)
    owner=[r["family"] for r in f["exposure_inputs"]]
    a=normalization(X);z=normalization(Z)
    # Independent NumPy SVD for protected span/variance geometry.
    _,s,Vh=np.linalg.svd(a.numpy(),full_matrices=True)
    rank=int(np.count_nonzero(s>max(1e-10,s[0]*1e-9)));B=Vh[rank:].T;dim=B.shape[1]
    residual=(z.numpy()-a.numpy()[owner])@B
    _,sv,R=np.linalg.svd(residual,full_matrices=False)
    usable=int(np.count_nonzero(sv>max(1e-10,sv[0]*1e-9)))
    k=min(max(1,dim//2),16,usable)
    assert (rank,dim,k)==(receipt["anchor_rank"],receipt["null_dim"],receipt["selected_rank"])
    U=torch.tensor(receipt["basis"],dtype=torch.float64)
    assert U.shape==(f["width"],receipt["applied_rank"])
    assert np.allclose(U.T.numpy()@U.numpy(),np.eye(U.shape[1]),atol=1e-10)
    if U.shape[1]:assert np.max(np.abs(a.numpy()@U.numpy()))<1e-8
    lam=receipt["strength"]
    assert abs(lam- (0. if mode=="native" or not k else .75*math.sqrt(k/dim) if mode=="isotropic" else .75))<1e-12
    if mode=="learned":
        expected=B@R[:k].T
        assert np.allclose(U.numpy()@U.numpy().T,expected@expected.T,atol=1e-7)
    if mode in ("full","isotropic"):
        assert np.allclose(U.numpy()@U.numpy().T,B@B.T,atol=1e-8)
    delta=-lam*((W.double()@U)@U.T)
    new=(W.double()+delta).float()
    shift=float(((new.double()-W.double())@a.T).abs().max())
    assert abs(shift-receipt["max_projection_drift"])<1e-12
    assert abs(float((new.double()-W.double()).norm())-receipt["delta_norm"])<1e-10
    assert abs(float(np.sum(residual**2))-receipt["residual_energy"])<1e-9
    h=copy.deepcopy(initial);h.w_in_ec.copy_(new)
    checks=[]
    for r,v in zip(f["anchors"],X,strict=True):
        ec=h.encode_ec(v[None,:],ach=.8)
        drift=float((ec.flatten()-torch.tensor(r["ec"],dtype=torch.float32)).abs().max())
        dg=h.dg_code(ec*r["scale"],track_usage=False)
        checks.append(dict(ec_drift=drift,dg_unchanged=dg.flatten().nonzero().flatten().tolist()==r["dg"]))
    assert checks==receipt["prefix_checks"]
    accepted=max(r["ec_drift"] for r in checks)<=1e-4 and all(r["dg_unchanged"] for r in checks)
    assert accepted==receipt["accepted"]
    actual=new if accepted else W
    assert data_sha256(actual)==receipt["actual_W_sha256"]
    return actual,dict(accepted=accepted,rank=rank,null_dim=dim,selected_rank=k,applied_rank=U.shape[1],strength=lam,
                       delta_norm=receipt["delta_norm"],max_prefix_phase_projection_drift=shift,
                       max_prefix_ec_drift=max(r["ec_drift"] for r in checks),
                       variance_before=float(np.sum(residual**2)),
                       variance_after=float(np.sum(((z.numpy()-a.numpy()[owner])@(np.eye(f["width"])-lam*U.numpy()@U.numpy().T)@B)**2)))


def write_audit(initial,W,rows,inputs):
    # Reconstruct actual EC and DG from input and recorded theta scalar,
    # compare exact native physical writer receipt. No model learning here.
    h=copy.deepcopy(initial);h.w_in_ec.copy_(W)
    for r,x in zip(rows,inputs,strict=True):
        v=torch.tensor(x,dtype=torch.float32)
        assert data_sha256(v)==r["input_sha256"] and data_sha256(W)==r["W_ec_sha256"]
        ec=h.encode_ec(v[None,:],ach=.8);dg=h.dg_code(ec*r["scale"],track_usage=False)
        assert data_sha256(ec.flatten())==r["ec_sha256"] and ec.flatten().tolist()==r["ec"]
        assert data_sha256(dg)==r["dg_sha256"] and dg.flatten().nonzero().flatten().tolist()==r["dg"]
        raw=(torch.relu(h.dg_to_ca3_sparse(dg))*(.5+.5*float(torch.tensor(.8)))).flatten()
        assert data_sha256(h._binarize(raw))==r["code_sha256"]


def fixture(f,policies,metrics):
    anchors=f["anchors"];width=len(anchors[0]["writer_code"])
    cfg=HippocampusCfg(n_ec=f["width"],n_dg=128,n_ca3=128,ca3_steps=6)
    initial=Hippocampus(cfg,seed=f["seed"])
    W=initial.w_in_ec
    assert W.tolist()==f["initial_W"] and initial.grid_phase.tolist()==f["grid_phase"] and initial.grid_freq.tolist()==f["grid_freq"]
    bank=[int.from_bytes(np.packbits(np.asarray(r["writer_code"])>0).tobytes(),"big") for r in anchors]
    cells=[r["concept"] for r in anchors];dg_bank=[set(r["dg"]) for r in anchors]
    ec_bank=torch.tensor([r["ec"] for r in anchors],dtype=torch.float64)
    ec_bank=ec_bank/ec_bank.norm(dim=1,keepdim=True).clamp(min=1e-12)
    hashes=[data_sha256(torch.tensor(v["input"],dtype=torch.float32)) for v in f["panel"]]
    prefix_inputs=f["centers"][:f["start"]]
    ex_inputs=[v["input"] for v in f["exposure_inputs"]];dist_inputs=[v["input"] for v in f["distractor_inputs"]]
    trained={data_sha256(torch.tensor(v,dtype=torch.float32)) for v in prefix_inputs+ex_inputs+dist_inputs}
    assert all(pin not in trained for q,pin in zip(f["panel"],hashes) if q["noise"]>0)
    write_audit(initial,W,anchors,prefix_inputs)
    write_audit(initial,W,f["acquisition"],ex_inputs)
    writer_replay(anchors+f["acquisition"],prefix_inputs+ex_inputs,f["capacity"])
    audit={}
    for mode in MODES:
        candidate,r=fit_audit(f,mode,initial)
        arm=f["arms"][mode]
        write_audit(initial,candidate,arm["exposures"],ex_inputs)
        write_audit(initial,candidate,arm["distractors"],dist_inputs)
        writer_replay(anchors+arm["exposures"]+arm["distractors"],prefix_inputs+ex_inputs+dist_inputs,f["capacity"])
        assert arm["n_stored"]==arm["final_tick"]==len(prefix_inputs+ex_inputs+dist_inputs)
        audit[mode]=dict(**r,additional_training_ticks=len(ex_inputs+dist_inputs))
    read_ticks=0;ablation_ticks=0
    def read(mode,stage,receipt):
        nonlocal read_ticks,ablation_ticks
        assert len(receipt["rows"])==receipt["physical_ticks"]==len(f["panel"])
        if stage=="ablation":ablation_ticks+=len(f["panel"])
        else:read_ticks+=len(f["panel"])
        for t,(q,r,pin) in enumerate(zip(f["panel"],receipt["rows"],hashes,strict=True)):
            assert r["tick"]==receipt["start_tick"]+t+1 and r["input_sha256"]==pin
            dg=set(r["dg_indices"]);overlap=[len(dg&v) for v in dg_bank];order=sorted(range(len(overlap)),key=lambda i:(-overlap[i],i))
            a,b=order[:2];dg_rank=[a if overlap[a]>overlap[b] else -1,overlap[a],overlap[a]-overlap[b]]
            assert r["dg"]==dg_rank
            ec=torch.tensor(r["ec_vector"],dtype=torch.float32)
            assert data_sha256(ec[None,:])==r["ec_sha256"]
            v=ec.double();s=ec_bank@(v/v.norm().clamp(min=1e-12));order=sorted(range(len(s)),key=lambda i:(-float(s[i]),i))
            a,b=order[:2];ec_rank=[a if s[a]>s[b] else -1,float(s[a]),float(s[a]-s[b])]
            assert ec_rank==r["ec"]
            if stage=="ablation":
                baseline=f["arms"]["native"]["retention"]["rows"][t]
                assert r["ec_sha256"]==baseline["ec_sha256"] and r["dg_indices"]==baseline["dg_indices"] and r["raw_bits"]==baseline["raw_bits"]
            values=tally(r,q["label"],width,bank,cells);values["dg"]=(dg_rank,None);values["ec"]=(ec_rank,None)
            for channel,(rank,bitacc) in values.items():
                label=q["label"];top,score,gap=rank
                p=policies[channel if channel in ("concept","dg","ec") else "ca3"]["best"]
                a=top>=0 and gap>0;b=a and score>=p["threshold"] and gap>=p["margin"]
                group="novel" if label<0 else "old" if label<8 else "new"
                for noise in (None,q["noise"]):
                    k=(f["seed"],f["width"],f["scenario"],mode,stage,channel,group,noise)
                    v=metrics[k];v["n"]+=1
                    for prefix,take in (("u",a),("g",b)):
                        outcome=("unknown" if take else "unknown_abstain") if label<0 else ("correct" if label==top else "wrong") if take else "abstain"
                        v[prefix+"_"+outcome]+=1
                    if bitacc is not None:v["bit_matches"]+=round(bitacc*width);v["bit_total"]+=width
                    if channel=="dg" and label>=0:v["dg_overlap"]+=len(dg&dg_bank[label]);v["dg_possible"]+=len(dg_bank[label])
                    if channel=="ec" and label>=0:v["ec_cosine_sum"]+=float(s[label]);v["ec_cosine_count"]+=1
    read("common","baseline",f["baseline"])
    assert f["baseline"]["start_tick"]==f["start"]
    for mode in MODES:
        arm=f["arms"][mode]
        read(mode,"post",arm["post"]);read(mode,"retention",arm["retention"])
        if "ablation" in arm:read(mode,"ablation",arm["ablation"])
    return dict(seed=f["seed"],width=f["width"],scenario=f["scenario"],arms=audit,
                prefix_ticks=len(prefix_inputs),shared_acquisition_ticks=len(ex_inputs),
                read_ticks=read_ticks,ablation_ticks=ablation_ticks)


def physical_replay(f):
    cfg=HippocampusCfg(n_ec=f["width"],n_dg=128,n_ca3=128,ca3_steps=6)
    initial=Hippocampus(cfg,seed=f["seed"]);h=copy.deepcopy(initial);count=0
    for v,r in zip(f["centers"][:f["start"]],f["anchors"],strict=True):
        h.reset_ca3_sequence();o=h.step(torch.tensor(v,dtype=torch.float32),ach=.8,adenosine=0.,learn=True)
        assert data_sha256(h.w_ca3)==r["after_auto_sha256"] and data_sha256(o.dg)==r["dg_sha256"];count+=1
    for mode in MODES:
        arm=f["arms"][mode];c=copy.deepcopy(h)
        W,_=fit_audit(f,mode,initial);c.w_in_ec.copy_(W)
        for stage,rows,inputs in (("post",arm["exposures"],f["exposure_inputs"]),("retention",arm["distractors"],f["distractor_inputs"])):
            for sample,r in zip(inputs,rows,strict=True):
                c.reset_ca3_sequence();o=c.step(torch.tensor(sample["input"],dtype=torch.float32),ach=.8,adenosine=0.,learn=True)
                assert data_sha256(c.w_ca3)==r["after_auto_sha256"] and data_sha256(o.dg)==r["dg_sha256"];count+=1
            qowner=copy.deepcopy(c)
            for q,row in zip(f["panel"],arm[stage]["rows"],strict=True):
                o=qowner.step(torch.tensor(q["input"],dtype=torch.float32),ach=.8,adenosine=0.,learn=False)
                assert data_sha256(o.ca3)==row["actual_ca3_sha256"] and data_sha256(o.ec)==row["ec_sha256"];count+=1
    return count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True);p.add_argument("--raw",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with gzip.open(a.raw,"rt") as s:raw=json.load(s)
    with gzip.open(a.prior_dev,"rt") as s:dev=json.load(s)
    assert runtime_source_sha256()==raw["source_sha256"]
    assert hashlib.sha256(a.prior_dev.read_bytes()).hexdigest()==raw["prior_dev_sha256"]
    assert raw["policies"]["dg"]=={"best":{"threshold":2,"margin":1}} and raw["policies"]["ec"]=={"best":{"threshold":.9,"margin":.1}}
    assert {k:v for k,v in raw["policies"].items() if k not in ("dg","ec")}==dev["policies"]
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
    print("AUDIT",sum(x["additional_training_ticks"] for f in audits for x in f["arms"].values()),"arm training ticks",
        sum(f["prefix_ticks"]+f["shared_acquisition_ticks"] for f in audits),"shared prefix + acquisition",
        sum(f["read_ticks"] for f in audits),"primary reads",sum(f["ablation_ticks"] for f in audits),"ablation reads",
        result["native_independent_replay_ticks"],"independent replay ticks")
if __name__=="__main__":main()
