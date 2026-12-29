"""Independent native writer reconstruction, read operator and held rank audit."""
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
from tools.probes.cam_ec_residual_shrink_audit import fit_audit,write_audit
from tools.probes.cam_observation_curriculum_probe import frozen_sha

MODES=("native","uniform","writer_mean","principal","random","gain_matched")


def native_matrix(rows,capacity):
    width=len(rows[0]["writer_code"]);W=torch.zeros(width,width)
    for i,r in enumerate(rows):
        if i>=capacity:W.mul_(capacity/(capacity+1.))
        x=torch.tensor(r["writer_code"],dtype=torch.float32)
        d=x[:,None]*x[None,:]/width;d.fill_diagonal_(0.)
        W=(W+d).clamp(-1.,1.)
        assert data_sha256(W)==r["after_auto_sha256"]
    return W


def operator_audit(W,codes,mode,receipt,seed):
    V=W.double();n=len(V);r=receipt["operator"]
    q=torch.tensor(r["direction"],dtype=torch.float64)
    assert abs(float(q.norm())-1)<1e-12
    uniform=torch.full((n,),1/math.sqrt(n),dtype=torch.float64)
    mean=codes.double().mean(0);mean=mean/mean.norm() if float(mean.norm())>1e-10 else uniform
    # Verify direction independently of the proposer, then reproduce native
    # fixed FP32 numerical operator and compare with matrix projection.
    if mode in ("native","uniform"):assert torch.equal(q,uniform)
    elif mode=="writer_mean":assert torch.allclose(q,mean,atol=1e-12,rtol=0.)
    elif mode=="random":
        drawn=torch.randn(n,generator=torch.Generator().manual_seed(seed),dtype=torch.float64);drawn/=drawn.norm()
        assert torch.equal(drawn,q)
    else:
        ev=np.linalg.eigvalsh(V.numpy())[-1]
        assert abs(float(q@V@q)-ev)<1e-8 and float((V@q-ev*q).norm())<1e-8
    if mode=="native":
        operator=W.clone();factor=1.
    else:
        v=V@q
        Y=V-q[:,None]*v[None,:]-v[:,None]*q[None,:]+(q@v)*(q[:,None]*q[None,:])
        Y=(Y+Y.T)*.5;Y.fill_diagonal_(0.)
        P=np.eye(n)-np.outer(q.numpy(),q.numpy())
        independent=P@V.numpy()@P;np.fill_diagonal(independent,0.)
        assert np.allclose(independent,Y.numpy(),atol=1e-12,rtol=1e-12)
        factor=float(Y.norm()/V.norm()) if float(V.norm())>0 else 1.
        operator=(V*factor if mode=="gain_matched" else Y).float()
    assert data_sha256(operator)==receipt["operator_sha256"]
    assert torch.equal(operator,operator.T) and bool((operator.diag()==0).all())
    assert factor==r["gain_match"]
    assert abs(float((operator.double()-V).norm())-r["delta_norm"])<1e-10
    assert abs(float(operator.double().norm())-r["effective_norm"])<1e-10
    assert abs(float(q@operator.double()@q)-r["q_rayleigh_after"])<1e-10
    assert abs(abs(float(q@mean))-r["mean_alignment"])<1e-10
    assert abs(float(torch.linalg.eigvalsh(operator.double())[-1])-r["eigenvalue_after"])<1e-10
    return operator,r


def initial_and_training(f,encoder):
    cfg=HippocampusCfg(n_ec=f["width"],n_dg=128,n_ca3=128,ca3_steps=6);initial=Hippocampus(cfg,seed=f["seed"])
    W=initial.w_in_ec
    assert W.tolist()==f["initial_W"]
    prefix_inputs=f["centers"][:f["start"]]
    ex_inputs=[v["input"] for v in f["exposure_inputs"]];dist_inputs=[v["input"] for v in f["distractor_inputs"]]
    fit_f=dict(**f,arms=f["encoders"])
    candidate,fit=fit_audit(fit_f,encoder,initial)
    enc=f["encoders"][encoder]
    write_audit(initial,W,f["anchors"],prefix_inputs)
    write_audit(initial,W,f["acquisition"],ex_inputs)
    write_audit(initial,candidate,enc["exposures"],ex_inputs)
    write_audit(initial,candidate,enc["distractors"],dist_inputs)
    allrows=f["anchors"]+enc["exposures"]+enc["distractors"]
    writer_replay(allrows,prefix_inputs+ex_inputs+dist_inputs,f["capacity"])
    learned=native_matrix(allrows,f["capacity"])
    assert data_sha256(learned)==enc["learned_W_sha256"] and learned.tolist()==enc["learned_W"]
    return initial,candidate,learned,torch.tensor([r["writer_code"] for r in allrows],dtype=torch.float32),fit


def fixture(f,policies,metrics):
    anchors=f["anchors"];width=len(anchors[0]["writer_code"])
    bank=[int.from_bytes(np.packbits(np.asarray(r["writer_code"])>0).tobytes(),"big") for r in anchors]
    cells=[r["concept"] for r in anchors];dg_bank=[set(r["dg"]) for r in anchors]
    hashes=[data_sha256(torch.tensor(v["input"],dtype=torch.float32)) for v in f["panel"]]
    trained={data_sha256(torch.tensor(v,dtype=torch.float32)) for v in f["centers"][:f["start"]]}
    trained.update(data_sha256(torch.tensor(q["input"],dtype=torch.float32)) for q in f["exposure_inputs"]+f["distractor_inputs"])
    assert all(pin not in trained for q,pin in zip(f["panel"],hashes) if q["noise"]>0)
    audit={};read_ticks=0
    for encoder in ("native","full"):
        initial,candidate,W,codes,fit=initial_and_training(f,encoder)
        modes={}
        base=f["encoders"][encoder]["arms"]["native"]["read"]["rows"]
        for mode in MODES:
            arm=f["encoders"][encoder]["arms"][mode]
            op,r=operator_audit(W,codes,mode,arm,f["seed"]+148)
            panel=arm["read"];assert panel["physical_ticks"]==len(f["panel"])==len(panel["rows"])
            read_ticks+=len(f["panel"])
            changed=0
            for t,(q,row,pin,b) in enumerate(zip(f["panel"],panel["rows"],hashes,base,strict=True)):
                assert row["tick"]==panel["start_tick"]+t+1 and row["input_sha256"]==pin
                assert row["ec_sha256"]==b["ec_sha256"] and row["dg_indices"]==b["dg_indices"] and row["raw_bits"]==b["raw_bits"]
                changed+=row["actual_ca3_sha256"]!=b["actual_ca3_sha256"]
                dg=set(row["dg_indices"]);overlap=[len(dg&v) for v in dg_bank];order=sorted(range(len(overlap)),key=lambda i:(-overlap[i],i))
                a,bidx=order[:2];dg_rank=[a if overlap[a]>overlap[bidx] else -1,overlap[a],overlap[a]-overlap[bidx]]
                assert row["dg"]==dg_rank
                values=tally(row,q["label"],width,bank,cells);values["dg"]=(dg_rank,None)
                for channel,(rank,bitacc) in values.items():
                    label=q["label"];top,score,gap=rank
                    p=policies[channel if channel in ("concept","dg") else "ca3"]["best"]
                    a=top>=0 and gap>0;b=a and score>=p["threshold"] and gap>=p["margin"]
                    group="novel" if label<0 else "old" if label<8 else "new"
                    for noise in (None,q["noise"]):
                        k=(f["seed"],f["width"],f["scenario"],encoder,mode,channel,group,noise)
                        v=metrics[k];v["n"]+=1
                        for prefix,take in (("u",a),("g",b)):
                            outcome=("unknown" if take else "unknown_abstain") if label<0 else ("correct" if label==top else "wrong") if take else "abstain"
                            v[prefix+"_"+outcome]+=1
                        if bitacc is not None:v["bit_matches"]+=round(bitacc*width);v["bit_total"]+=width
            modes[mode]=dict(**r,actual_ca3_changed=changed)
        assert abs(modes["principal"]["effective_norm"]-modes["gain_matched"]["effective_norm"])<2e-6
        audit[encoder]=dict(fit=fit,modes=modes,additional_training_ticks=len(f["exposure_inputs"])+len(f["distractor_inputs"]))
    return dict(seed=f["seed"],width=f["width"],scenario=f["scenario"],encoders=audit,
                prefix_ticks=len(f["anchors"]),acquisition_ticks=len(f["acquisition"]),read_ticks=read_ticks)


def physical_replay(f):
    count=0
    for encoder in ("native","full"):
        h,candidate,W,codes,fit=initial_and_training(f,encoder);enc=f["encoders"][encoder]
        for x,r in zip(f["centers"][:f["start"]],f["anchors"],strict=True):
            h.reset_ca3_sequence();o=h.step(torch.tensor(x,dtype=torch.float32),ach=.8,adenosine=0.,learn=True)
            assert data_sha256(h.w_ca3)==r["after_auto_sha256"] and data_sha256(o.dg)==r["dg_sha256"];count+=1
        h.w_in_ec.copy_(candidate)
        for sample,r in zip(f["exposure_inputs"]+f["distractor_inputs"],enc["exposures"]+enc["distractors"],strict=True):
            h.reset_ca3_sequence();o=h.step(torch.tensor(sample["input"],dtype=torch.float32),ach=.8,adenosine=0.,learn=True)
            assert data_sha256(h.w_ca3)==r["after_auto_sha256"] and data_sha256(o.dg)==r["dg_sha256"];count+=1
        h.reset_ca3_sequence()
        assert data_sha256(h.w_ca3)==enc["learned_W_sha256"] and frozen_sha(h)==enc["trained_sha256"]
        for mode in MODES:
            arm=enc["arms"][mode];op,_=operator_audit(W,codes,mode,arm,f["seed"]+148)
            c=copy.deepcopy(h);c.w_ca3.copy_(op)
            for q,row in zip(f["panel"],arm["read"]["rows"],strict=True):
                o=c.step(torch.tensor(q["input"],dtype=torch.float32),ach=.8,adenosine=0.,learn=False)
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
    assert raw["policies"]["dg"]=={"best":{"threshold":2,"margin":1}}
    assert {k:v for k,v in raw["policies"].items() if k!="dg"}==dev["policies"]
    metrics=defaultdict(Counter)
    audits=[fixture(f,raw["policies"],metrics) for f in raw["held"]]
    combined=defaultdict(Counter)
    for k,v in metrics.items():combined[k[3:]].update(v)
    for row in raw["summary"]:
        v=combined[(row["encoder"],row["mode"],row["channel"],row["group"],row["noise"])]
        assert v["n"]==row["n"]
        for key,prefix in (("guarded","g"),("unguarded","u")):
            assert all(v[prefix+"_"+field]==val for field,val in row[key].items())
    paired=defaultdict(Counter)
    for f in raw["held"]:
        for encoder in ("native","full"):
            arms=f["encoders"][encoder]["arms"]
            for q,a0,b0 in zip(f["panel"],arms["native"]["read"]["rows"],arms["writer_mean"]["read"]["rows"],strict=True):
                if q["label"]<0:continue
                k=(encoder,"old" if q["label"]<8 else "new")
                c=paired[k];label=q["label"];raw_ok=a0["raw"][0]==label
                native_ok=a0["ca3"][0]==label;mean_ok=b0["ca3"][0]==label
                c["raw_correct"]+=raw_ok;c["native_correct"]+=native_ok;c["mean_correct"]+=mean_ok
                c["raw_misses_recovered"]+=not raw_ok and mean_ok;c["raw_correct_lost"]+=raw_ok and not mean_ok
                c["native_misses_recovered"]+=not native_ok and mean_ok;c["native_correct_lost"]+=native_ok and not mean_ok
    result=dict(source_sha256=raw["source_sha256"],raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),
                paired=[dict(encoder=k[0],group=k[1],**v) for k,v in paired.items()],
                fixtures=audits,native_independent_replay_ticks=physical_replay(raw["held"][0]),
                metrics=[dict(seed=k[0],width=k[1],scenario=k[2],encoder=k[3],mode=k[4],channel=k[5],group=k[6],noise=k[7],**v) for k,v in metrics.items()],
                aggregate=[dict(encoder=k[0],mode=k[1],channel=k[2],group=k[3],noise=k[4],**v) for k,v in combined.items()])
    with a.out.open("x") as s:json.dump(result,s,separators=(",",":"),allow_nan=False)
    print("AUDIT",sum(x["additional_training_ticks"] for f in audits for x in f["encoders"].values()),"arm training ticks",
        sum(f["prefix_ticks"]+f["acquisition_ticks"] for f in audits),"shared prefix + acquisition",
        sum(f["read_ticks"] for f in audits),"primary reads",result["native_independent_replay_ticks"],"independent replay ticks")
if __name__=="__main__":main()
