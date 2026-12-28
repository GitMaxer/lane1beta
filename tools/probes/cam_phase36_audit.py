"""Reconstruct actual native projector-only mistake-gated writes and history."""
import argparse,copy,json,math
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256


def reconstruct(g):
    state=copy.deepcopy(g["start_state"]);W=torch.tensor(g["start_projector"],dtype=torch.float32)
    assert data_sha256(state)==g["start_sha256"] and data_sha256(W)==g["start_projector_sha256"]
    p=g["policy"];mode=g["mode"];sham={tuple(x) for x in g["sham_skip"]}
    total=dict(events=0,writes=0,skips=0,wrong=0,repeat_contexts=0,memory_only_updates=0,
               would_memorized_skip=0,applied_norm_sum=0.)
    for r in g["rows"]:
        logits=torch.tensor(r["actual_logits"],dtype=torch.float32);x=torch.tensor(r["actual_read"],dtype=torch.float32);e=torch.tensor(r["actual_error"],dtype=torch.float32)
        assert data_sha256(logits)==r["raw_logits_sha256"]
        col=r["target_col"];other=logits.double().clone();other[col]=-torch.inf
        margin=float(logits[col].double()-other.max());wrong=bool(int(logits.argmax())!=col)
        key=r["context_key"];tick=r["native_tick"];prior=state["entries"].get(key)
        assert state["last_tick"] is None or tick>state["last_tick"]
        trace=0. if prior is None else prior["trace"]*math.exp(-(tick-prior["tick"])/p["trace_tau"])
        immediate=wrong or margin<p["confidence_margin"] or r["contested"]
        memory=immediate or trace>p["trace_threshold"]
        assert margin==r["margin"] and wrong==r["wrong"] and trace==r["prior_trace"]
        assert immediate==r["immediate_update"] and memory==r["memorized_update"]
        slot=(r["pair_index"],r["position"])
        apply=True if mode=="observe" else immediate if mode=="mistake_only" else memory if mode=="memorized" else slot not in sham
        assert apply==r["actual_projector_write"]
        before=W.clone()
        if apply:W.add_(torch.outer(x,e),alpha=r["gain"])
        applied=float((W-before).norm())
        assert data_sha256(W)==r["after_projector_sha256"] and math.isclose(applied,r["actual_applied_norm"],abs_tol=2e-7,rel_tol=0.)
        state["entries"][key]=dict(trace=max(trace,float(wrong)),tick=tick,
            seen=(0 if prior is None else prior["seen"])+1,mistakes=(0 if prior is None else prior["mistakes"])+int(wrong))
        state["last_tick"]=tick;state["observations"]+=1
        assert data_sha256(state)==r["state_sha256"] and state["entries"][key]["trace"]==r["trace_after"]
        total["events"]+=1;total["writes"]+=int(apply);total["skips"]+=int(not apply)
        total["wrong"]+=int(wrong);total["repeat_contexts"]+=int(prior is not None)
        total["memory_only_updates"]+=int(memory and not immediate);total["would_memorized_skip"]+=int(not memory)
        total["applied_norm_sum"]+=applied
    assert data_sha256(state)==g["end_sha256"] and data_sha256(W)==g["end_projector_sha256"]
    assert state["observations"]==g["end_count"] and total["skips"]==g["skipped"]
    return total


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    old_events=0;summary={}
    for r in rows:
        old=reconstruct(r["old_training"]["gate"]);old_events+=old["events"];pilot=r["novel_pilot"]
        observe=r["arms"]["observe"]["training"]["gate"]
        if "yoked_sham" in r["arms"]:
            sham=r["arms"]["yoked_sham"]["training"]["gate"]
            assert len(sham["sham_skip"])==sum(not x["memorized_update"] for x in observe["rows"])
            assert r["sham_plan"]==sham["sham_skip"]
        for mode,arm in r["arms"].items():
            train=arm["training"];g=train["gate"]
            assert g["start_sha256"]==r["old_training"]["gate"]["end_sha256"]
            assert g["start_projector_sha256"]==r["old_training"]["gate"]["end_projector_sha256"]
            assert train["physical_ticks"]==pilot["physical_ticks"]
            assert [x["frame_tick_ids"] for x in train["physical_receipts"]]==[x["frame_tick_ids"] for x in pilot["physical_receipts"]]
            assert [(x["tick_before"],x["tick_after"]) for x in train["query_receipts"]]==[(x["tick_before"],x["tick_after"]) for x in pilot["query_receipts"]]
            assert [(x["pair_index"],x["position"],x["target"],x["raw_logits_sha256"]) for x in train["credit_receipts"] if x["updated"]]==[
                (x["pair_index"],x["position"],x["target"],x["raw_logits_sha256"]) for x in g["rows"]]
            counts=reconstruct(g)
            z=summary.setdefault(mode,dict(**{k:0 for k in counts},actual_training_ticks=0,evaluation_ticks=0,
                old_free_before=0,old_free_after=0,old_free_lost=0,old_free_gained=0,old_margin_delta=[],groups={}))
            for k,v in counts.items():z[k]+=v
            z["actual_training_ticks"]+=train["physical_ticks"];z["evaluation_ticks"]+=arm["evaluation"]["physical_ticks"]
            ret=arm["retention"]
            for k in ("free_before","free_after","free_lost","free_gained"):z["old_"+k]+=ret[k]
            z["old_margin_delta"].extend(x["delta"] for x in ret["position_rows"] if x["delta"] is not None)
            for name,v in arm["evaluation"]["results"]["native"].items():
                a=z["groups"].setdefault(name,dict(positions=0,eventful=0,correct=0,free_cases=0,free_correct=0,both_correct=0))
                a["positions"]+=v["conditional"]["positions"];a["eventful"]+=v["conditional"]["eventful_positions"]
                a["correct"]+=v["conditional"]["correct_positions"];a["free_cases"]+=len(v["free_case_receipts"])
                a["free_correct"]+=sum(x["completed_correct"] for x in v["free_case_receipts"]);a["both_correct"]+=v["free"]["both_correct"]
    for z in summary.values():
        values=z.pop("old_margin_delta");z["old_common_eventful_positions"]=len(values)
        z["old_mean_margin_delta"]=sum(values)/len(values) if values else None
        z["projector_skip_fraction"]=z["skips"]/z["events"]
    return dict(status="AUDITED_NATIVE_LOCAL_MISTAKE_PROJECTOR",source_sha256=rows[0]["source_sha256"],fixtures=len(rows),
                actual_common_old_events=old_events,arms=summary,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();result=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
