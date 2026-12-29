"""Independent exact native dose/decay, yoke and held-rank reconstruction."""
from __future__ import annotations
import argparse,ast,copy,gzip,hashlib,json,math,subprocess,types
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_observation_curriculum_audit import tally

MODES=("adaptive","native","uniform","shuffled","delta_only","decay_only")


def audit_writes(f,mode):
    a=f["arms"][mode];rows=a["receipts"];ds=a["dose_receipts"]
    assert a["final_tick"]==a["n_stored"]==len(rows)==len(f["samples"])
    assert len(ds)==(0 if mode=="native" else len(rows))
    codes=np.asarray([r["writer_code"] for r in rows],dtype=np.int64)
    assert np.array_equal(codes,np.asarray([r["writer_code"] for r in f["arms"]["native"]["receipts"]]))
    width=codes.shape[1];W=torch.zeros(width,width)
    start,stop=f["start"],f["stop"];capacity=f["capacity"]
    masses=[];decays=[];changed=0;zero=0;zero_same=0;comparisons=0
    protected_bits=0;limited=0;proposals=[];field_receipts=0;field_discrepancy=0.;attempt_count=0
    for t,(r,sample) in enumerate(zip(rows,f["samples"],strict=True)):
        assert r["before_count"]==t and r["tick"]==t+1 and r["family"]==sample["family"]
        assert data_sha256(torch.tensor(sample["input"],dtype=torch.float32))==r["input_sha256"]
        assert data_sha256(W)==r["pre_auto_sha256"]
        xi=torch.tensor(codes[t],dtype=torch.float32)
        assert set(codes[t])=={-1,1} and data_sha256(xi)==r["code_sha256"]
        base=capacity/(capacity+1.) if t>=capacity else 1.
        active=start<=t<stop
        if mode=="native":
            dose=delta_dose=decay_dose=1.
        else:
            d=ds[t]
            dots=codes[:t]@codes[t]
            novelty=1-max([0,*((dots*dots-width).tolist())])/(width*(width-1))
            assert d["novelty"]==novelty and d["comparisons"]==t and d["active"]==active
            assert d["source_sha256"]==r["code_sha256"] and d["tick"]==r["tick"]
            yoke_modes=("uniform","shuffled","field_uniform","field_shuffled","protected_uniform","protected_shuffled")
            if mode in ("field_deficit","field_protected") and active:
                margins=xi*(W@xi)
                # Independent FP64 calculation validates FP32 roundoff,
                # exact reported dose uses the actual FP32 local field.
                oracle=xi.double()*(W.double()@xi.double())
                field_discrepancy=max(field_discrepancy,float((oracle-margins.double()).abs().max()))
                assert field_discrepancy<1e-4
                proposal=math.fsum(float(min(1.,max(0.,1.-v))) for v in margins.tolist())/width
                # Actual implementation applies FP32 subtraction/clamp.
                exact=math.fsum((1.-margins).clamp(0,1).tolist())/width
                assert abs(proposal-exact)<1e-7
                assert d["field_margins"]==margins.tolist() and d["field_proposal"]==exact
                proposals.append(exact);field_receipts+=1
                if mode=="field_deficit":assert d["dose"]==exact
                else:
                    bank=torch.tensor(codes[:start],dtype=torch.float32)
                    protected=bank*(bank@W.T)>.1
                    assert int(protected.sum())==d["protected_bits"]
                    dw=xi[:,None]*xi[None,:]/width;dw.fill_diagonal_(0.)
                    validated=[]
                    for fraction in (1.,.75,.5,.25,0.):
                        dose_=exact*fraction
                        cand=W.clone();factor_=base**dose_
                        if factor_!=1.:cand.mul_(factor_)
                        cand+=(dw if dose_==1. else dw*dose_)
                        cand.clamp_(-1.,1.)
                        lost=int((protected&(bank*(bank@cand.T)<0)).sum())
                        validated.append(dict(dose=dose_,lost=lost))
                        if lost==0:break
                    assert validated==d["attempts"] and d["dose"]==validated[-1]["dose"]
                    assert data_sha256(cand)==d["expected_auto_sha256"]==r["after_auto_sha256"]
                    protected_bits+=int(protected.sum());limited+=d["dose"]<exact;attempt_count+=len(validated)
            elif mode not in yoke_modes:assert d["dose"]==(novelty if active else 1.)
            if not active:assert d["dose"]==1.
            dose=d["dose"]
            delta_dose=1. if mode=="decay_only" else dose
            decay_dose=1. if mode=="delta_only" else dose
            assert d["delta_dose"]==delta_dose and d["decay_dose"]==decay_dose
            assert d["base_decay"]==base and d["actual_decay"]==base**decay_dose
            comparisons+=t
        factor=pow(base,decay_dose)
        before=data_sha256(W)
        if factor!=1.:W.mul_(factor)
        assert data_sha256(W)==r["decayed_auto_sha256"]
        raw=xi[:,None]*xi[None,:]/width;raw.fill_diagonal_(0.)
        delta=raw if delta_dose==1. else raw*delta_dose
        assert data_sha256(delta)==r["delta_sha256"]
        if mode!="native":
            assert ds[t]["base_delta_sha256"]==data_sha256(raw)
            assert ds[t]["actual_delta_sha256"]==data_sha256(delta)
        W=(W+delta).clamp(-1.,1.)
        assert data_sha256(W)==r["after_auto_sha256"]
        if active:
            changed+=r["after_auto_sha256"]!=before;zero+=delta_dose==0
            zero_same+=delta_dose==0 and factor==1. and r["after_auto_sha256"]==before
            masses.append(delta_dose);decays.append(decay_dose if t>=capacity else 0.)
    return dict(training_ticks=len(rows),actual_novelty_comparisons=comparisons,
                active_ticks=stop-start,nonzero_delta_count=len(masses)-zero,
                matrix_changed_count=changed,zero_delta=zero,zero_delta_no_decay_same=zero_same,
                delta_mass=math.fsum(masses),decay_log_mass=math.fsum(decays),
                field_receipts=field_receipts,field_proposal_mass=math.fsum(proposals),field_max_fp64_delta=field_discrepancy,
                protected_bits=protected_bits,limited=limited,attempt_count=attempt_count)


def fixture(f,policies,metrics,*,modes=MODES,yokes=None):
    start,stop=f["start"],f["stop"];width=len(f["anchors"][0]["writer_code"])
    bank=[int.from_bytes(np.packbits(np.asarray(r["writer_code"])>0).tobytes(),"big") for r in f["anchors"]]
    cells=[r["concept"] for r in f["anchors"]]
    hashes=[data_sha256(torch.tensor(v["input"],dtype=torch.float32)) for v in f["panel"]]
    training_hashes={data_sha256(torch.tensor(v["input"],dtype=torch.float32)) for v in f["samples"]}
    assert all(pin not in training_hashes for q,pin in zip(f["panel"],hashes) if q["noise"]>0)
    audit={m:audit_writes(f,m) for m in modes}
    if yokes is None:yokes={"uniform":"adaptive","shuffled":"adaptive"}
    for mode,source_mode in yokes.items():
        adaptive=f["arms"][source_mode]["dose_receipts"]
        control=f["arms"][mode]["dose_receipts"]
        for lo,hi in ((start,max(start,min(stop,f["capacity"]))),(max(start,min(stop,f["capacity"])),stop)):
            a=[r["dose"] for r in adaptive[lo:hi]];b=[r["dose"] for r in control[lo:hi]]
            assert abs(math.fsum(a)-math.fsum(b))<1e-12
            if mode.endswith("shuffled"):assert sorted(a)==sorted(b)
            elif b:assert len(set(b))==1
        assert abs(audit[mode]["delta_mass"]-audit[source_mode]["delta_mass"])<1e-12
        assert abs(audit[mode]["decay_log_mass"]-audit[source_mode]["decay_log_mass"])<1e-12
    raw_witness={}
    read_ticks=0
    def read(mode,stage,receipt):
        nonlocal read_ticks
        assert receipt["physical_ticks"]==len(f["panel"])==len(receipt["rows"])
        read_ticks+=len(f["panel"])
        for t,(q,r,pin) in enumerate(zip(f["panel"],receipt["rows"],hashes,strict=True)):
            assert r["tick"]==receipt["start_tick"]+t+1 and r["input_sha256"]==pin
            assert -1<=q["label"]<start
            raw=raw_witness.setdefault((stage,t),r["raw_bits"])
            assert r["raw_bits"]==raw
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
    assert f["baseline"]["start_tick"]==start
    for mode in modes:
        arm=f["arms"][mode]
        assert arm["post"]["start_tick"]==stop and arm["retention"]["start_tick"]==len(f["samples"])
        read(mode,"post",arm["post"])
        read(mode,"retention",arm["retention"])
    return dict(seed=f["seed"],width=f["width"],scenario=f["scenario"],read_ticks=read_ticks,arms=audit)


def unscoped_native_replay(f):
    cfg=HippocampusCfg(n_ec=f["width"],n_dg=128,n_ca3=128,ca3_steps=6)
    h=Hippocampus(cfg,seed=f["seed"])
    arm=f["arms"]["native"];ticks=0
    for t,(sample,r) in enumerate(zip(f["samples"],arm["receipts"],strict=True),1):
        h.reset_ca3_sequence();h.step(torch.tensor(sample["input"],dtype=torch.float32),ach=.8,adenosine=0.,learn=True)
        assert data_sha256(h.w_ca3)==r["after_auto_sha256"] and h.last_winner_concept_idx==r["concept"]
        ticks+=1
        if t in (f["stop"],len(f["samples"])):
            result=arm["post" if t==f["stop"] else "retention"]
            c=copy.deepcopy(h)
            for q,row in zip(f["panel"],result["rows"],strict=True):
                out=c.step(torch.tensor(q["input"],dtype=torch.float32),ach=.8,adenosine=0.,learn=False)
                assert data_sha256(out.ca3)==row["actual_ca3_sha256"] and c.last_winner_concept_idx==row["concept"]
                ticks+=1
    return ticks



def compare_parent_native(fixtures):
    # Extract the exact parent method, not a reconstruction; no archive
    # checkout or mutation of production objects. Other active source files
    # are identical except for no-scope auto writer dispatch.
    rev="d87d81fdcccc3fd90854af57244434f27f22efdf"
    prior=subprocess.run(["git","show",rev+":ziwago/memory/hippocampus.py"],
                         check=True,capture_output=True,text=True).stdout
    node=next(m for c in ast.parse(prior).body if isinstance(c,ast.ClassDef) and c.name=="Hippocampus"
              for m in c.body if isinstance(m,ast.FunctionDef) and m.name=="ca3_store")
    ns={"torch":torch}
    exec(compile(ast.Module(body=[node],type_ignores=[]),"<pinned-parent-ca3-store>","exec"),ns)
    from tools.probes.cam_observation_curriculum_probe import frozen_sha
    ticks=0;seen=set()
    for f in fixtures:
        if f["seed"] in seen:continue
        seen.add(f["seed"])
        h=Hippocampus(HippocampusCfg(n_ec=f["width"],n_dg=128,n_ca3=128,ca3_steps=6),seed=f["seed"])
        old=copy.deepcopy(h)
        old.ca3_store=types.MethodType(ns["ca3_store"],old)
        for sample in f["samples"]:
            x=torch.tensor(sample["input"],dtype=torch.float32)
            old.reset_ca3_sequence();h.reset_ca3_sequence()
            a=old.step(x,ach=.8,adenosine=0.,learn=True);b=h.step(x,ach=.8,adenosine=0.,learn=True)
            assert data_sha256(a.ca3)==data_sha256(b.ca3) and frozen_sha(old)==frozen_sha(h)
            ticks+=1
        for q in f["panel"]:
            x=torch.tensor(q["input"],dtype=torch.float32)
            a=old.step(x,ach=.8,adenosine=0.,learn=False);b=h.step(x,ach=.8,adenosine=0.,learn=False)
            assert data_sha256(a.ca3)==data_sha256(b.ca3) and old.last_winner_concept_idx==h.last_winner_concept_idx
            ticks+=1
        assert frozen_sha(old)==frozen_sha(h)
    return dict(parent_sha256=hashlib.sha256(prior.encode()).hexdigest(),parent_commit=rev,paired_ticks=ticks,seeds=sorted(seen))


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
                fixtures=audits,native_unscoped_ticks=unscoped_native_replay(raw["held"][0]),parent_compatibility=compare_parent_native(raw["held"]),
                metrics=[dict(seed=k[0],width=k[1],scenario=k[2],mode=k[3],stage=k[4],channel=k[5],group=k[6],noise=k[7],**v) for k,v in metrics.items()],
                aggregate=[dict(mode=k[0],stage=k[1],channel=k[2],group=k[3],noise=k[4],**v) for k,v in combined.items()])
    with a.out.open("x") as s:json.dump(result,s,separators=(",",":"),allow_nan=False)
    print("AUDIT",sum(x["training_ticks"] for f in audits for x in f["arms"].values()),"actual training ticks",
        sum(f["read_ticks"] for f in audits),"actual read ticks",result["native_unscoped_ticks"],"unscoped native ticks")

if __name__=="__main__":main()
