"""Independent materialized local gradient matching and actual native W audit."""
import argparse,json,math,random
from pathlib import Path
import torch
from tools.probes.cam_phase37_audit import counts
from ziwago.organism.trainer_handoff import data_sha256

def materialized(X,W,targets):
    logits=torch.stack([x@W for x in X]);e=-torch.softmax(logits,dim=1);e[torch.arange(len(X)),targets]+=1.
    G=torch.stack([torch.outer(x.double(),v.double()).flatten() for x,v in zip(X,e,strict=True)])
    return G,logits

def err(G,ids,b):
    return float((G[list(ids)].sum(0)-(b/len(G))*G.sum(0)).square().sum())

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1;samples=[]
    for r in rows:
        bank=[dict(**{k:v for k,v in x.items() if k!="feature"},feature=torch.tensor(x["feature"],dtype=torch.float32)) for x in r["historical_bank"]]
        assert data_sha256(bank)==r["bank_sha256"]
        gt={x["native_tick"]:x for x in r["old_training"]["gate"]["rows"]}
        for e in bank:
            g=gt[e["tick_ids"][-1]];assert g["actual_projector_write"] and data_sha256(torch.tensor(g["actual_read"],dtype=torch.float32))==e["feature_sha256"] and g["target"]==e["target"]
        X=torch.stack([e["feature"] for e in bank]);cols=torch.tensor([e["token_ids"].index(e["target"]) for e in bank])
        ref=torch.tensor(r["reference_W"],dtype=torch.float32);assert data_sha256(ref)==r["reference_sha256"]
        cur=torch.tensor(r["arms"]["uniform"]["replay"]["start_W"],dtype=torch.float32)
        G,logits=materialized(X,cur,cols);R,_=materialized(X,ref,cols);normG=float(G.square().sum());normR=float(R.square().sum())
        sample={}
        for mode,a in r["arms"].items():
            replay=a["replay"];ids=replay["ids"];b=replay["budget"];assert ids==sorted(set(ids)) and len(ids)==b
            assert replay["start_W"]==r["arms"]["uniform"]["replay"]["start_W"]
            eG=err(G,ids,b);eR=err(R,ids,b);dual=eG/max(normG,1e-30)+eR/max(normR,1e-30)
            for k,v in (("current",eG),("reference",eR),("dual",dual)):
                assert math.isclose(replay["objective"][k],v,rel_tol=1e-9,abs_tol=1e-10)
            if mode=="uniform":
                ix=list(range(len(bank)));random.Random(r["seed"]).shuffle(ix);assert ids==sorted(ix[:b])
            elif mode=="error":
                loss=-torch.log_softmax(logits,dim=1)[torch.arange(len(X)),cols];assert ids==sorted(sorted(range(len(X)),key=lambda i:(-float(loss[i]),i))[:b])
            else:
                selection=replay["selection"];assert selection["final_objective"]<=selection["greedy_objective"]+1e-12
                assert math.isclose(selection["final_objective"],eG if mode=="gram" else dual,rel_tol=1e-9,abs_tol=1e-10)
                assert all(x["after"]<x["before"] for x in selection["swaps"])
            W=cur.clone()
            for v,i in zip(replay["rows"],ids,strict=True):
                e=bank[i];x=e["feature"];t=cols[i];logit=x@W
                assert v["index"]==i and v["target"]==e["target"] and v["source_ticks"]==e["tick_ids"] and v["feature_sha256"]==e["feature_sha256"]
                assert v["physical_ticks"]==v["mesh_credit_event_ticks"]==0 and math.isclose(v["actual_loss"],float(-torch.log_softmax(logit,dim=0)[t]),abs_tol=1e-6,rel_tol=0.)
                error=-torch.softmax(logit,dim=0);error[t]+=1.;before=W.clone();W.add_(torch.outer(x,error),alpha=.1)
                assert data_sha256(W)==v["after_W_sha256"] and math.isclose(float((W-before).norm()),v["actual_applied_norm"],abs_tol=1e-7,rel_tol=0.)
            assert data_sha256(W)==replay["end_W_sha256"] and replay["protected_exact"] and replay["actual_projector_updates"]==b
            sample[mode]=dict(objective=replay["objective"],writes=b,gram_bytes=replay["gram_bytes"],hypothetical_full_gradient_bytes=replay["hypothetical_full_gradient_bytes"],language=counts(a["evaluation"]))
        samples.append(dict(seed=r["seed"],actual_events=len(bank),control=counts(r["ordinary_no_replay"]),arms=sample))
    return dict(status="AUDITED_NATIVE_EXACT_GRADIENT_CORESET",source_sha256=rows[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
