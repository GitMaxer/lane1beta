"""Independent native paired observation and derived local readout audit."""
import argparse,json,math
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_phase37_audit import counts

def paired(r,g):
    a,b=r["before"][g],r["after"][g];x=[];y=[];keys=set();ticks=0
    assert len(a)==len(b)
    for u,v in zip(a,b,strict=True):
        assert u["key"]==v["key"] not in keys and u["group"]==v["group"]==g
        keys.add(u["key"])
        for row,anchor in ((u,r["old_anchor"]),(v,r["new_anchor"])):
            assert row["source_sha256"]==r["source_sha256"] and row["anchor_sha256"]==anchor
            assert row["native_dot_exact"] and len(row["physical_tick_ids"])==row["physical_ticks"]>0
            ticks+=row["physical_ticks"]+row["preparation_ticks"]
            if row["eventful"]:assert data_sha256(torch.tensor(row["feature"],dtype=torch.float32))==row["decoder_input_sha256"]
        if u["eventful"] and v["eventful"]:
            x.append(torch.tensor(u["feature"],dtype=torch.float32));y.append(torch.tensor(v["feature"],dtype=torch.float32))
    return torch.stack(x),torch.stack(y),keys,ticks

def dual_transport(x,y):
    # Independent residual dual solve and bound, same declared constants.
    X=x.double();Y=y.double();L=.1*float((X*X).sum()/len(X));A=torch.linalg.solve(X@X.T+L*torch.eye(len(X),dtype=torch.float64),Y-X)
    def f(z):
        d=(z.double()@X.T)@A
        d=d*torch.minimum(torch.ones_like(d.norm(dim=-1,keepdim=True)),.5*z.double().norm(dim=-1,keepdim=True)/d.norm(dim=-1,keepdim=True).clamp_min(1e-30))
        return (z.double()+d).float()
    return f,data_sha256([X,A])

def err(x,y):
    return float((x.double()-y.double()).square().sum()/y.double().square().sum().clamp_min(1e-30))

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    summaries=[]
    for r in rows:
        X,Y,fit,t1=paired(r,"fit");U,V,dev,t2=paired(r,"dev");A,B,test,t3=paired(r,"test")
        assert not fit&dev and not fit&test and not test&dev
        forward,fh=dual_transport(X,Y);reverse,rh=dual_transport(Y,X)
        c=r["calibration"]
        assert c["forward_sha256"]==fh and c["reverse_sha256"]==rh
        vals=dict(dev_identity=err(U,V),dev_aligned=err(forward(U),V),dev_reverse_identity=err(V,U),dev_reverse_aligned=err(reverse(V),U),
                 dev_cycle=err(reverse(forward(U)),U))
        for k,v in vals.items():assert math.isclose(c[k],v,rel_tol=0.,abs_tol=1e-12)
        admitted=vals["dev_aligned"]<.98*vals["dev_identity"] and vals["dev_reverse_aligned"]<.98*vals["dev_reverse_identity"] and vals["dev_cycle"]<vals["dev_identity"]
        assert c["admitted"]==admitted
        h=r["heldout"]
        assert h["count"]==len(A) and h["identity"]==err(A,B) and h["aligned"]==err(forward(A),B)
        bank=[dict(**{k:v for k,v in e.items() if k!="feature"},feature=torch.tensor(e["feature"],dtype=torch.float32)) for e in r["historical_bank"]]
        assert data_sha256(bank)==r["bank_sha256"]
        bytick={x["native_tick"]:x for x in r["old_training"]["gate"]["rows"]}
        for e in bank:
            g=bytick[e["tick_ids"][-1]]
            assert g["actual_projector_write"] and data_sha256(torch.tensor(g["actual_read"],dtype=torch.float32))==e["feature_sha256"] and g["target"]==e["target"]
        arms={}
        for mode,a in r["arms"].items():
            replay=a["replay"];W=torch.tensor(replay["start_W"],dtype=torch.float32)
            expected=[] if mode=="aligned_gate" and not admitted else r["indices"]
            assert [v["index"] for v in replay["rows"]]==expected
            for v in replay["rows"]:
                e=bank[v["index"]];z=forward(e["feature"]) if mode!="raw" else e["feature"]
                assert v["derived"]==(mode!="raw") and data_sha256(z)==v["used_feature_sha256"] and data_sha256(e["feature"])==v["source_feature_sha256"]
                assert v["source_ticks"]==e["tick_ids"] and v["relative_displacement"]<=.500001 and v["physical_ticks"]==v["mesh_credit_event_ticks"]==0
                t=e["token_ids"].index(e["target"]);logits=z@W;loss=float(-torch.log_softmax(logits,dim=0)[t])
                assert math.isclose(v["actual_native_loss"],loss,abs_tol=1e-6,rel_tol=0.)
                delta=-torch.softmax(logits,dim=0);delta[t]+=1.;old=W.clone();W.add_(torch.outer(z,delta),alpha=.1)
                assert data_sha256(W)==v["after_W_sha256"] and math.isclose(float((W-old).norm()),v["applied_norm"],abs_tol=1e-7,rel_tol=0.)
            assert data_sha256(W)==replay["end_W_sha256"] and replay["protected_exact"] and replay["actual_projector_updates"]==len(expected)
            arms[mode]=dict(writes=len(expected),language=counts(a["evaluation"]))
        summaries.append(dict(seed=r["seed"],actual_paired_fit=len(X),actual_paired_dev=len(U),actual_paired_test=len(A),physical_observation_ticks=t1+t2+t3,
             calibration=c,heldout=h,control=counts(r["ordinary_no_replay"]),arms=arms))
    return dict(status="AUDITED_NATIVE_EXACT_PAIRED_DRIFT_ALIGNMENT",source_sha256=rows[0]["source_sha256"],samples=summaries,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
