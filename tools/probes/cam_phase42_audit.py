"""Audit soft observed trust bounds via dual and independent primal systems."""
import argparse,json,math
from pathlib import Path
import torch

from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_phase37_audit import counts
from tools.probes.cam_phase38_audit import audit as strict_audit


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    base=strict_audit([{**r,"arms":{k:v for k,v in r["arms"].items() if k in ("native_error","raw","protected")}} for r in rows])
    live=base["live"];samples=[]
    for r,previous in zip(rows,base["samples"],strict=True):
        bank=r["historical_bank"];X=torch.tensor([b["feature"] for b in bank],dtype=torch.float32)
        T=torch.tensor([b["token_ids"].index(b["target"]) for b in bank],dtype=torch.long)
        N=torch.tensor([b["actual_read"] for b in r["new_training"]["gate"]["rows"]],dtype=torch.float32)
        O=X.double();D=N.double();hist=previous["hist"];actual_live=previous["live"]
        # Native error-replay control can be reconstructed from its actual
        # SGD receipts, so report its same observed-new drift as well.
        nr=r["arms"]["native_error"]["replay"];nw=torch.tensor(nr["start_projector"],dtype=torch.float32);start_nw=nw.clone()
        for event in nr["rows"]:
            i=event["index"];e=-torch.softmax(X[i]@nw,dim=0);e[T[i]]+=1.
            nw.add_(torch.outer(X[i],e),alpha=.1*nr["gain"])
            assert data_sha256(nw)==event["projector_after_sha256"]
        assert data_sha256(nw)==nr["end_projector_sha256"]
        nz=N@start_nw;na=N@nw;ndrift=float((na-nz).abs().max())
        top=nz.topk(2,dim=-1).values
        cert=top[:,0]-top[:,1]>2*ndrift;changes=na.argmax(-1)!=nz.argmax(-1)
        assert not bool((cert&changes).any())
        hist["native_error"].update(new_maximum=ndrift,new_margin_certified=int(cert.sum()),
            new_winner_changes=int(changes.sum()),observed_new_rows=len(N))
        for name,arm in r["arms"].items():
            if not name.startswith("soft"):continue
            rec=arm["replay"];p=rec["policy"];meas=rec["receipt"]
            W=torch.tensor(rec["start_projector"],dtype=torch.float32)
            assert data_sha256(W)==rec["start_projector_sha256"]==r["new_training"]["gate"]["end_projector_sha256"]
            assert rec["new_features_sha256"]==data_sha256(N) and rec["bank_sha256"]==r["bank_sha256"]
            assert rec["physical_ticks"]==rec["actual_native_learn_batch_updates"]==0 and rec["protected_exact"]
            E=-torch.softmax(O@W.double(),dim=-1);E[torch.arange(len(O)),T]+=1.
            eye=torch.eye(W.shape[0],dtype=torch.float64)
            newz=N@W;top=newz.topk(2,dim=-1).values;margins=top[:,0]-top[:,1]
            trials=meas["trials"];schedule=(0.,.01,.03,.1,.3,1.,3.,10.,30.,100.,300.,1e3,3e3,1e4,3e4,1e5)
            assert [v["mu"] for v in trials]==list(schedule[:len(trials)])
            Wend=W;selected=None;primal_max=0.
            for j,t in enumerate(trials):
                mu=t["mu"]
                # Build full stacked matrix, independent algebra; use direct
                # primal system for a second independently computed witness.
                A=torch.cat((O,D*math.sqrt(mu)),dim=0) if mu else O
                Y=torch.cat((E,torch.zeros((len(D),W.shape[1]),dtype=torch.float64))) if mu else E
                stacked=A.T@torch.linalg.solve(A@A.T+p["ridge"]*torch.eye(len(A),dtype=torch.float64),Y)
                iO=torch.eye(len(O),dtype=torch.float64);iD=torch.eye(len(D),dtype=torch.float64)
                if mu==0.:du=O.T@torch.linalg.solve(O@O.T+p["ridge"]*iO,E)
                else:
                    root=math.sqrt(mu);cross=O@D.T
                    H=torch.cat((torch.cat((O@O.T+p["ridge"]*iO,cross*root),dim=1),
                                 torch.cat((cross.T*root,D@D.T*mu+p["ridge"]*iD),dim=1)),dim=0)
                    U=torch.linalg.solve(H,Y);du=O.T@U[:len(O)]+D.T@(U[len(O):]*root)
                assert torch.allclose(du,stacked,rtol=1e-5,atol=2e-7)
                pr=torch.linalg.solve(O.T@O+mu*(D.T@D)+p["ridge"]*eye,O.T@E)
                primal_max=max(primal_max,float((du-pr).abs().max()))
                assert torch.allclose(du,pr,rtol=1e-5,atol=2e-7)
                raw_norm=float(du.norm());q=min(1.,p["radius"]/max(raw_norm,1e-12))
                V=(W.double()+du*q).float();newafter=N@V
                drift=float((newafter-newz).abs().max());norm=float((V.double()-W.double()).norm())
                assert math.isclose(t["raw_norm"],raw_norm,rel_tol=1e-7,abs_tol=1e-8)
                assert math.isclose(t["scale"],q,rel_tol=1e-7,abs_tol=1e-8)
                assert math.isclose(t["new_maximum"],drift,rel_tol=0.,abs_tol=2e-6)
                assert math.isclose(t["actual_norm"],norm,rel_tol=0.,abs_tol=2e-7)
                certified=margins>2*t["new_maximum"];changed=newafter.argmax(-1)!=newz.argmax(-1)
                assert not bool((certified&changed).any()) and t["certified_winner_changes"]==0
                assert int(certified.sum())==t["new_margin_certified"] and int(changed.sum())==t["new_winner_changes"]
                feasible=t["new_maximum"]<=p["max_new_drift"] and t["actual_norm"]<=p["radius"]+1e-5
                if feasible:
                    assert j==len(trials)-1 and t==meas["selected"];selected=t;Wend=V
            assert (selected is not None)==meas["admitted"]==bool(rec["actual_projector_atomic_writes"])
            if selected is None:assert len(trials)==len(schedule)
            assert data_sha256(Wend)==rec["end_projector_sha256"]
            def stats(V):
                z=X@V;l=-torch.log_softmax(z,dim=-1)[torch.arange(len(X)),T]
                return dict(loss=float(l.mean()),correct=int((z.argmax(-1)==T).sum()),count=len(X))
            assert stats(W)==rec["start"] and stats(Wend)==rec["end"]
            hist[name]=dict(start=rec["start"],end=rec["end"],receipt=meas,primal_dual_max_error=primal_max)
            actual_live[name]=counts(arm["evaluation"])
            dest=live.setdefault(name,{})
            for k,vals in actual_live[name].items():
                group=dest.setdefault(k,{})
                for field,value in vals.items():group[field]=group.get(field,0)+value
        samples.append(dict(seed=r["seed"],hist=hist,live=actual_live))
    return dict(status="AUDITED_NATIVE_SOFT_OBSERVED_REPLAY",source_sha256=rows[0]["source_sha256"],samples=samples,live=live,
                G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
