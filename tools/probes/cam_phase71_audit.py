"""Reconstruct native local auto W and independently score direct/live cues."""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch

from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_native_phase71 import inputs

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    samples=[];totals={}
    for r in rows:
        n=r["n_ca3"];load=r["load"];x,live=inputs(r["seed"],load,r["width"])
        rng=np.random.default_rng(r["seed"]+10000+load)
        masks={rate:rng.random((load,n))<rate for rate in (0.,.1,.25)}
        assert len({data_sha256(a["identity"]) for a in r["arms"].values()})==1
        sample={}
        for name,a in r["arms"].items():
            W=torch.zeros(n,n,dtype=torch.float32);codes=[]
            C=torch.ones(2,n,dtype=torch.float64);S=torch.full((2,n),.5,dtype=torch.float64)
            for i,v in enumerate(a["receipts"]):
                assert i==v["before_count"] and i+1==v["tick"] and data_sha256(W)==v["pre_auto_sha256"]
                xi=torch.tensor(v["writer_code"],dtype=torch.float32);assert data_sha256(xi)==v["code_sha256"] and data_sha256(torch.from_numpy(x[i]))==v["input_sha256"]
                codes.append(xi)
                if i>=a["capacity"]:W.mul_(a["capacity"]/(a["capacity"]+1.))
                assert data_sha256(W)==v["decayed_auto_sha256"]
                if name=="native":delta=torch.outer(xi,xi)/n
                else:
                    field=W@xi
                    if name=="storkey":
                        delta=(torch.outer(xi,xi)-torch.outer(xi,field)-torch.outer(field,xi)+2*W)/n
                        delta=(delta+delta.T)*.5
                    else:
                        err=2.*xi*torch.sigmoid(-2.*xi*field)
                        if name in ("logistic_zero","information"):
                            rec=a["information"][i];assert rec["tick"]==i+1 and rec["source_sha256"]==v["code_sha256"] and rec["field_sha256"]==data_sha256(field)
                            y=(xi>0).long();cols=torch.arange(n);p=torch.sigmoid(2.*field.double())
                            C*=.95;S*=.95;C[y,cols]+=1.;S[y,cols]+=p
                            mass=C.sum(0);q=S.sum(0)/mass;cond=S/C
                            hp=lambda z:torch.log1p(-z)-z.log()
                            ent=lambda z:-(z*z.log()+(1.-z)*torch.log1p(-z))
                            mi=ent(q)-((C/mass[None,:])*ent(cond)).sum(0)
                            info=2.*p*(1.-p)*(hp(q)-hp(cond[y,cols]))
                            sup=2.*(y.double()-p)
                            strength=0. if name=="logistic_zero" else .5
                            g=sup+(strength*info).clamp(-.25*sup.abs(),.25*sup.abs())
                            assert data_sha256(C)==rec["count_sha256"] and data_sha256(S)==rec["positive_sha256"] and rec["statistics_bytes"]==32*n
                            assert math.isclose(float(mi.mean()),rec["mean_soft_mi"],abs_tol=1e-14)
                            assert math.isclose(float(info.norm()),rec["information_norm"],abs_tol=1e-12)
                            assert math.isclose(float(sup.norm()),rec["supervised_norm"],abs_tol=1e-12)
                            assert math.isclose(float(g.norm()),rec["actual_error_norm"],abs_tol=1e-12)
                            if strength:err=g.to(W)
                        delta=(torch.outer(err,xi)+torch.outer(xi,err))/(2*n)
                delta.fill_diagonal_(0.)
                assert data_sha256(delta)==v["delta_sha256"] and float(delta.norm())==v["delta_norm"]
                if name in ("logistic_zero","information"):assert a["information"][i]["delta_sha256"]==v["delta_sha256"]
                W.add_(delta).clamp_(-1.,1.)
                assert data_sha256(W)==v["after_auto_sha256"]
            assert data_sha256(W)==a["auto_sha256"] and len(codes)==load==a["actual_training_ticks"]
            assert len(a["information"])==(load if name in ("logistic_zero","information") else 0)
            bank=torch.stack(codes);binary=(bank>0).float()
            def check_score(receipt,index,known):
                bits=torch.tensor(receipt["bits"],dtype=torch.float32)
                assert bits.shape==(n,) and bool(((bits==0)|(bits==1)).all())
                sims=(binary==bits).float().mean(-1);top=torch.argsort(sims,descending=True,stable=True)
                assert int(top[0])==receipt["top1"] and float(sims[top[0]])==receipt["top1_score"] and float(sims[top[0]]-sims[top[1]])==receipt["margin"]
                if known:return dict(known=1,top1=int(top[0]==index),bit_correct=int((bits==binary[index]).sum()),bits=n,ties=int(receipt["margin"]==0))
                return dict(unknown=1,unknown_high_bit_agreement=int(receipt["top1_score"]>=.9))
            summary={}
            def add(section,noise,data):
                k=f"{section}:{noise}"
                for label,value in data.items():summary.setdefault(k,{})[label]=summary.setdefault(k,{}).get(label,0)+value
            for v in a["direct"]:
                i=v["index"];rate=v["noise"];expected=bank[i].clone();expected[torch.from_numpy(masks[rate][i])]*=-1
                assert v["cue"]==expected.int().tolist()
                add("direct",rate,check_score(v,i,True))
                rawbits=(expected>0).float()
                scores=(binary==rawbits).float().mean(-1);top=torch.argsort(scores,descending=True,stable=True)
                raw_receipt=dict(bits=rawbits.int().tolist(),top1=int(top[0]),top1_score=float(scores[top[0]]),margin=float(scores[top[0]]-scores[top[1]]))
                add("direct_raw",rate,check_score(raw_receipt,i,True))
                completed=torch.tensor(v["bits"],dtype=torch.float32)
                add("direct_change",rate,dict(changed=int(not torch.equal(completed,rawbits)),total=1,corrected_top1=int(v["top1"]==i and int(top[0])!=i),degraded_top1=int(v["top1"]!=i and int(top[0])==i)))
            tick=load
            for v in a["actual_queries"]:
                i=v["index"];noise=v["noise"];tick+=1
                assert v["tick"]==tick and data_sha256(torch.from_numpy(live[noise][i]))==v["input_sha256"]
                assert v["known"]==(i<load)
                for section in ("raw","completed"):
                    add(section,noise,check_score(v[section],i,v["known"]))
                if v["known"]:
                    raw,completed=v["raw"],v["completed"]
                    add("live_change",noise,dict(changed=int(raw["bits"]!=completed["bits"]),total=1,
                        corrected_top1=int(completed["top1"]==i and raw["top1"]!=i),degraded_top1=int(completed["top1"]!=i and raw["top1"]==i)))
            assert tick-load==a["actual_read_ticks"]==len(a["actual_queries"])
            sample[name]=summary
            for section,stats in summary.items():
                dest=totals.setdefault(str(load),{}).setdefault(name,{}).setdefault(section,{})
                for k,v in stats.items():dest[k]=dest.get(k,0)+v
        assert sample["logistic"]==sample["logistic_zero"] and r["arms"]["logistic"]["auto_sha256"]==r["arms"]["logistic_zero"]["auto_sha256"]
        samples.append(dict(seed=r["seed"],load=load,arms=sample))
    return dict(status="AUDITED_NATIVE_SOFT_INFORMATION_CA3_WRITER",source_sha256=rows[0]["source_sha256"],samples=samples,totals=totals,
                G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
