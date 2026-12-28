"""Reconstruct native local auto W and independently score direct/live cues."""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch

from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_native_phase59 import inputs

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
            W=torch.zeros(n,n,dtype=torch.float32);codes=[];Q=torch.empty(n,0,dtype=torch.float64)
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
                        receipt=a["subspace"][i];q=xi.double()
                        for _ in range(2):
                            if Q.shape[1]:q=q-Q@(Q.T@q)
                        residual=float(q.norm());accepted=residual>1e-8*float(xi.double().norm()) and Q.shape[1]<min(64,n-1)
                        assert receipt["rank_before"]==Q.shape[1] and receipt["accepted"]==accepted and receipt["tick"]==i+1
                        if accepted:q=q/residual;Q=torch.cat((Q,q[:,None]),dim=1)
                        assert receipt["rank_after"]==Q.shape[1] and receipt["basis_sha256"]==data_sha256(Q) and receipt["source_sha256"]==v["code_sha256"]
                        assert receipt["basis_bytes"]==Q.numel()*8 and receipt["residual_norm"]==residual
                        if name=="decayed":
                            delta=torch.outer(q,q).float() if accepted else torch.zeros_like(W)
                        else:
                            target=(Q@Q.T).float();target.fill_diagonal_(0.);delta=target-W
                delta.fill_diagonal_(0.)
                assert data_sha256(delta)==v["delta_sha256"] and float(delta.norm())==v["delta_norm"]
                if name in ("decayed","projection"):assert receipt["delta_sha256"]==v["delta_sha256"]
                W.add_(delta).clamp_(-1.,1.)
                assert data_sha256(W)==v["after_auto_sha256"]
            assert data_sha256(W)==a["auto_sha256"] and len(codes)==load==a["actual_training_ticks"]
            bank=torch.stack(codes);binary=(bank>0).float()
            if name in ("decayed","projection"):
                assert len(a["subspace"])==load and float((Q.T@Q-torch.eye(Q.shape[1],dtype=torch.float64)).abs().max())<1e-9
                if name=="projection":
                    target=(Q@Q.T).float();target.fill_diagonal_(0.);assert torch.allclose(W,target,rtol=0.,atol=2e-7)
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
                # Direct code-nearest alone can be high even if the native
                # recurrence adds no correction. Compare identical raw cue.
                cue_bits=(expected>0).float();sim=(binary==cue_bits).float().mean(-1);top=torch.argsort(sim,descending=True,stable=True)
                raw=dict(bits=cue_bits.int().tolist(),top1=int(top[0]),top1_score=float(sim[top[0]]),margin=float(sim[top[0]]-sim[top[1]]))
                add("direct_raw",rate,check_score(raw,i,True))
                add("direct_change",rate,dict(changed=int(raw["bits"]!=v["bits"]),corrected_bits=int((torch.tensor(v["bits"])==binary[i]).sum())-int((cue_bits==binary[i]).sum())))
            tick=load
            for v in a["actual_queries"]:
                i=v["index"];noise=v["noise"];tick+=1
                assert v["tick"]==tick and data_sha256(torch.from_numpy(live[noise][i]))==v["input_sha256"]
                assert v["known"]==(i<load)
                for section in ("raw","completed"):
                    add(section,noise,check_score(v[section],i,v["known"]))
            assert tick-load==a["actual_read_ticks"]==len(a["actual_queries"])
            if name in ("decayed","projection"):summary["subspace"]=dict(rank=Q.shape[1],basis_bytes=Q.numel()*8,accepted=sum(v["accepted"] for v in a["subspace"]))
            sample[name]=summary
            for section,stats in summary.items():
                dest=totals.setdefault(str(load),{}).setdefault(name,{}).setdefault(section,{})
                for k,v in stats.items():dest[k]=dest.get(k,0)+v
        samples.append(dict(seed=r["seed"],load=load,arms=sample))
    return dict(status="AUDITED_NATIVE_EXACT_CA3_ORTHOGONAL_SUBSPACE",source_sha256=rows[0]["source_sha256"],samples=samples,totals=totals,
                G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
