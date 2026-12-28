"""Independently verify captured physical events and every historical native CE write."""
import argparse,json,math,random
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256


def reconstruct(r):
    old=r["old_training"]; bank=[dict(x,feature=torch.tensor(x["feature"],dtype=torch.float32)) for x in r["historical_bank"]]
    for b in bank:
        if "sketch_feature" in b:b["sketch_feature"]=torch.tensor(b["sketch_feature"],dtype=torch.float64)
        if "sketch_error" in b:b["sketch_error"]=torch.tensor(b["sketch_error"],dtype=torch.float32)
    assert data_sha256(bank)==r["bank_sha256"]==old["capture"]["bank_sha256"]
    assert len(bank)==old["capture"]["records"]==len(old["gate"]["rows"])
    assert old["capture"]["feature_bytes"]==sum(e["feature"].numel()*4 for e in bank)
    receipt_by_slot={(x["pair_index"],x["position"]):x for x in old["credit_receipts"] if x["updated"]}
    previous=-1
    for b,g in zip(bank,old["gate"]["rows"],strict=True):
        assert b["target"]==g["target"] and b["context_key"]==g["context_key"] and b["logits_sha256"]==g["raw_logits_sha256"]
        assert b["tick_ids"]==receipt_by_slot[g["pair_index"],g["position"]]["physical_tick_ids"]
        assert b["tick_ids"][0]>previous and b["manifest"]==old["manifest"] and b["source_sha256"]==r["source_sha256"]
        assert data_sha256(b["feature"])==b["feature_sha256"]==data_sha256(torch.tensor(g["actual_read"],dtype=torch.float32))
        previous=b["tick_ids"][-1]
    X=torch.stack([b["feature"] for b in bank]);cols=torch.tensor([b["token_ids"].index(b["target"]) for b in bank])
    new=r["new_training"];pilot=r["novel_pilot"]
    assert new["physical_ticks"]==pilot["physical_ticks"]
    assert [g["frame_tick_ids"] for g in new["physical_receipts"]]==[g["frame_tick_ids"] for g in pilot["physical_receipts"]]
    ans={}
    for name,arm in r["arms"].items():
        rr=arm["replay"];W=torch.tensor(rr["start_projector"],dtype=torch.float32)
        assert data_sha256(W)==rr["start_projector_sha256"]==new["gate"]["end_projector_sha256"]
        assert rr["protected_exact"] and rr["bank_sha256"]==r["bank_sha256"]
        def loss_and_stats():
            z=X@W;loss=-torch.log_softmax(z,dim=-1)[torch.arange(len(bank)),cols]
            return loss,dict(loss=float(loss.mean()),correct=int((z.argmax(-1)==cols).sum()),count=len(bank))
        _,ss=loss_and_stats();assert ss==rr["start"]
        remaining=list(range(len(bank)));random.Random(rr["seed"]).shuffle(remaining);used={}
        for row in rr["rows"]:
            losses,_=loss_and_stats()
            if name=="uniform":i=remaining[0]
            elif name=="recent":i=max(remaining,key=lambda j:(bank[j]["tick_ids"][-1],-j))
            elif name=="error":i=max(remaining,key=lambda j:(float(losses[j]),-j))
            else:i=max(remaining,key=lambda j:(float(losses[j])/math.sqrt(1.+used.get(bank[j]["target"],0)),-j))
            remaining.remove(i);b=bank[i];used[b["target"]]=used.get(b["target"],0)+1
            assert row["index"]==i and row["target"]==b["target"] and row["source_tick_ids"]==b["tick_ids"] and row["feature_sha256"]==b["feature_sha256"]
            assert row["pre_historical_loss"]==float(losses[i]) and row["physical_ticks"]==row["mesh_credit_event_ticks"]==0
            x=b["feature"];z=x@W;e=-torch.softmax(z,dim=0);e[cols[i]]+=1.
            assert float(-torch.log_softmax(z,dim=0)[cols[i]])==row["actual_native_loss"]
            before=W.clone();W.add_(torch.outer(x,e),alpha=.1*rr["gain"])
            assert data_sha256(W)==row["projector_after_sha256"]
            assert math.isclose(float((W-before).norm()),row["actual_applied_norm"],abs_tol=2e-7,rel_tol=0.)
        _,es=loss_and_stats();assert es==rr["end"] and data_sha256(W)==rr["end_projector_sha256"]
        assert rr["physical_ticks"]==0 and rr["actual_projector_updates"]==rr["budget"]==len(rr["rows"])
        ans[name]=dict(events=len(rr["rows"]),start_loss=ss["loss"],end_loss=es["loss"],start_correct=ss["correct"],end_correct=es["correct"],count=ss["count"])
    return ans


def counts(e):
    return {k:dict(conditional_correct=v["conditional"]["correct_positions"],eventful=v["conditional"]["eventful_positions"],positions=v["conditional"]["positions"],free_correct=sum(x["completed_correct"] for x in v["free_case_receipts"]),free_cases=len(v["free_case_receipts"]),both_correct=v["free"]["both_correct"]) for k,v in e["results"]["native"].items()}


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    sums={};samples=[]
    for r in rows:
        rec=reconstruct(r);arms={"no_replay":counts(r["ordinary_no_replay"])}
        for name,arm in r["arms"].items():arms[name]=counts(arm["evaluation"])
        samples.append(dict(seed=r["seed"],trace_events=len(r["historical_bank"]),trace_bytes=r["old_training"]["capture"]["feature_bytes"],temporal_encoder_drift=r["temporal_encoder_drift"],mesh_encoder_drift=r["mesh_encoder_drift"],old_before=counts(r["old_baseline"]),historical=rec,arms=arms))
        for name,groups in arms.items():
            dest=sums.setdefault(name,{})
            for k,vals in groups.items():
                target=dest.setdefault(k,{})
                for field,value in vals.items():target[field]=target.get(field,0)+value
    return dict(status="AUDITED_NATIVE_HISTORICAL_READOUT_REPLAY",source_sha256=rows[0]["source_sha256"],samples=samples,live=sums,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    result=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
