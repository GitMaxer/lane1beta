"""Independent native event source and local dual-Gram/protected W reconstruction."""
import argparse,json,math
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_phase37_audit import reconstruct,counts


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    samples=[];live={}
    for r in rows:
        native=dict(r,arms={"error":r["arms"]["native_error"]})
        nstats=reconstruct(native)["error"]
        bank=[dict(x,feature=torch.tensor(x["feature"],dtype=torch.float32)) for x in r["historical_bank"]]
        X=torch.stack([x["feature"] for x in bank]);T=torch.tensor([x["token_ids"].index(x["target"]) for x in bank])
        gate=r["new_training"]["gate"];N=torch.stack([torch.tensor(x["actual_read"],dtype=torch.float32) for x in gate["rows"]])
        actual=[x for x in r["new_training"]["credit_receipts"] if x["updated"]]
        assert len(actual)==len(gate["rows"])
        for x,y in zip(actual,gate["rows"],strict=True):
            assert (x["pair_index"],x["position"],x["target"],x["raw_logits_sha256"])==(y["pair_index"],y["position"],y["target"],y["raw_logits_sha256"])
            assert data_sha256(torch.tensor(y["actual_logits"],dtype=torch.float32))==y["raw_logits_sha256"]
        arms={"no_replay":counts(r["ordinary_no_replay"])}
        hist={"native_error":nstats}
        for mode,arm in r["arms"].items():
            arms[mode]=counts(arm["evaluation"])
            if mode=="native_error":continue
            rec=arm["replay"];p=rec["policy"];meas=rec["receipt"]
            W=torch.tensor(rec["start_projector"],dtype=torch.float32)
            assert data_sha256(W)==rec["start_projector_sha256"]==gate["end_projector_sha256"]
            assert rec["new_features_sha256"]==data_sha256(N) and rec["bank_sha256"]==r["bank_sha256"]
            assert rec["physical_ticks"]==rec["actual_native_learn_batch_updates"]==0 and rec["actual_projector_atomic_writes"]==1 and rec["protected_exact"]
            xd=X.double();nd=N.double()
            _,sigma,Vt=torch.linalg.svd(nd,full_matrices=False)
            rank=int((sigma>max(1e-10,float(sigma.max())*1e-7)).sum());assert rank==meas["rank"]
            q=Vt[:rank].T.contiguous()
            if mode=="protected":basis=q
            elif mode=="sham":
                gen=torch.Generator().manual_seed(p["seed"]);basis=torch.linalg.qr(torch.randn(W.shape[0],rank,generator=gen,dtype=torch.float64),mode="reduced").Q
            else:basis=q[:,:0]
            Z=xd if not basis.numel() else xd-(xd@basis)@basis.T
            E=-torch.softmax(xd@W.double(),dim=-1);E[torch.arange(len(X)),T]+=1.
            delta=Z.T@torch.linalg.solve(Z@Z.T+p["ridge"]*torch.eye(len(Z),dtype=torch.float64),E)
            raw_norm=float(delta.norm());scale=min(1.,p["radius"]/max(raw_norm,1e-12))
            Wnew=(W.double()+delta*scale).float()
            assert data_sha256(Wnew)==rec["end_projector_sha256"]
            actual_delta=float((Wnew.double()-W.double()).norm());drift=float(((N@Wnew)-(N@W)).abs().max())
            assert actual_delta<=p["radius"]+1e-5 and (mode!="protected" or drift<=1e-5)
            assert math.isclose(actual_delta,meas["actual_norm"],rel_tol=0,abs_tol=1e-12)
            assert drift==meas["protected_new_max_logit_drift"]
            def stats(V):
                z=X@V;l=-torch.log_softmax(z,dim=-1)[torch.arange(len(X)),T]
                return dict(loss=float(l.mean()),correct=int((z.argmax(-1)==T).sum()),count=len(X))
            assert stats(W)==rec["start"] and stats(Wnew)==rec["end"]
            hist[mode]=dict(start=rec["start"],end=rec["end"],receipt=meas)
        samples.append(dict(seed=r["seed"],hist=hist,live=arms))
        for mode,groups in arms.items():
            dest=live.setdefault(mode,{})
            for k,vals in groups.items():
                target=dest.setdefault(k,{})
                for field,value in vals.items():target[field]=target.get(field,0)+value
    return dict(status="AUDITED_NATIVE_PROTECTED_DUAL_GRAM_REPLAY",source_sha256=rows[0]["source_sha256"],samples=samples,live=live,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    result=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
