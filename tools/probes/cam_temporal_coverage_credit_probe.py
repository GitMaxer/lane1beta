"""Actual expanded native temporal fixture, bounded triple coverage credit."""
import argparse,json
from pathlib import Path
import torch

from tools.probes.cam_epistemic_transfer_probe import collect
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_terminal_capture_recovery_probe import recovery_decision,compare_preterminal
from tools.probes.cam_staged_source_credit_probe import capture_rows
from tools.probes.cam_symmetric_pending_credit_probe import protect_completed_refusals
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_dht_version import VersionDeclaration,bind_native_versions
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,apply_sparse_terminal_margin
from ziwago.research.cam_staged_source_credit import train_guard
from ziwago.research.cam_temporal_coverage_credit import temporal_coverage_banks,TRAIN_KEYS,HELD_KEYS
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

WORLDS=(("A",5,True),("B",15,True),("C",25,True),("unknown",45,True),("conflict",35,True),("future",5,True),
        ("pending",5,False),("pending_B",15,False),("pending_C",25,False))
POLICY=SparseTerminalPolicy(outer_rounds=12,inner_iterations=2048,polish_rounds=4,fit_cap=96,terminal_cap=24)
V_CUES=(("cuefam8","cuefam8"),("cuefam8","cuefam9"),("cuefam8","quux"),("cuefam9","cuefam9"),("cuefam9","quux"))

def fixture(c,seed,variant):
    if variant not in ("standard","alternate_labels"):raise ValueError("Exact preregistered temporal vocabulary")
    groups=(("basal","predictions","bottom-up"),("top-down","integrate","dendrites")) if variant=="standard" else (("neurons","signals","sensory"),("inhibit","apical","not"))
    keys=tuple(FactKey(f"temporal-coverage-{j}","response",variant) for j in range(8))
    pairs=[];dec=[];line=[];specs=[]
    assert len({c.encode_text(w)[0] for w in ("cuefam8","cuefam9","quux")})==3
    for j,key in enumerate(keys):
        g=groups[j%2];offset=(seed+j//2)%3
        vals=g[offset:]+g[:offset]
        if (seed+j//2)%2:vals=vals[::-1]
        a,b,d=vals
        for k,(value,lo,hi) in enumerate(((a,0,10),(b,10,20),(d,20,30),(a,30,40),(b,30,40))):
            prompt=f"cuefam{j} {' '.join(V_CUES[k])} corge";query=f"cuefam{j} corge"
            assert len(c.encode_text(prompt))==4 and len(c.encode_text(value))==1 and c.encode_text(value)[0] not in c.encode_text(prompt)
            pairs.append(TokenizedDialogPair("cam_cxix_temporal_coverage",c.encode_text(prompt),c.encode_text(value),2.5,split="train"))
            dec.append(VersionDeclaration(f"k{j}v{k}",key,value,lo,hi,"caller-fixture"))
            line.append((f"fact-{j}",k));specs.append(dict(key=j,version=k,value=value,start=lo,end=hi,prompt=prompt,query=query))
    assert len(pairs)==40
    return keys,pairs,tuple(dec),tuple(line),specs

def collect_train(c,index,keys,end,availability):
    rows=[]
    for j in TRAIN_KEYS:
        group=[collect(c,index,keys[j],j,w,v,end,terminal=True,policy=availability,capture_terminal_delivery=True) for w,v in (("A",5),("B",15),("C",25),("conflict",35),("unknown",45))]
        rows.extend(group)
        rows.append(collect(c,index,keys[j],j,"retry_hold",5,end,terminal=True,policy=availability,events=False,retry=True,capture_terminal_delivery=True))
        miss=next((r for r in group[:3] if r["cues"][0]["state"]=="searched_miss"),None)
        if miss is not None:
            r=collect(c,index,keys[j],j,"retry_miss_"+miss["world"],miss["valid_at"],end,terminal=True,policy=availability,retry=True,capture_terminal_delivery=True)
            assert r["observed"][0]["feature_sha256"]==miss["observed"][0]["feature_sha256"]
            rows.append(r)
    return rows

def fit_bank(c,rows):
    loop=c.spiking_language_loop
    assert {r["key"] for r in rows}==set(TRAIN_KEYS)
    X=[];Y=[];selected=[];answer_keys=[];refusal_keys=[];retry_keys=[]
    def both(r):return len(r["conditional"])==2 and all(o["eventful"] for o in r["conditional"])
    def add(r,terminal=False):
        for p in (0,1) if terminal else (0,):
            X.append(r["conditional"][p]["feature"]);Y.append(loop.token_to_col[r["target"] if p==0 else c.eos_token_id]);selected.append((r["key"],r["world"],p))
    for j in TRAIN_KEYS:
        g={r["world"]:r for r in rows if r["key"]==j}
        answer=[g[w] for w in ("A","B","C")]
        if all(both(r) and r["cues"][0]["state"]=="supported" and r["conditional"][1]["argmax"]==c.eos_token_id for r in answer):
            answer_keys.append(j)
            for r in answer:add(r)
        invalid=[g[w] for w in ("conflict","unknown")]
        if all(both(r) and r["cues"][0]["state"]==r["world"] and not r["decision"]["allowed_ids"] and r["label"]=="halt" for r in invalid):
            refusal_keys.append(j)
            for r in invalid:add(r,True)
        for r in g.values():
            if r["retry"] and both(r):
                assert r["cues"][0]["state"] in ("pending","searched_miss") and r["label"]=="next"
                add(r,True);retry_keys.append((j,r["world"]))
    admission=dict(answer_keys=answer_keys,refusal_keys=refusal_keys,retry_keys=retry_keys)
    if not answer_keys or len(refusal_keys)<2 or not retry_keys:return None,admission
    qualified=[r for r in rows if r["world"] in ("A","B","C") and r["expected"] is not None and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==c.eos_token_id]
    protected=[(r["key"],r["world"],1) for r in qualified];T=[r["conditional"][1]["feature"] for r in qualified]
    assert 2<=len(X)<=66 and 1<=len(T)<=18
    return (torch.tensor(X,dtype=torch.float32),torch.tensor(Y,dtype=torch.long),torch.tensor(T,dtype=torch.float32),selected,protected),admission

def select_train(c,index,keys,end,availability,anchor,source,base):
    attempts=[];eligible=[i for i,b in enumerate(base) if b["conditional"][0]["eventful"] and not b["conditional"][1]["eventful"]]
    for cap in (0,1,2):
        if cap and not eligible:break
        fit=list(base);recoveries=[]
        if cap:
            for i in eligible:
                b=base[i];other=collect(c,index,keys[b["key"]],b["key"],b["world"],b["valid_at"],b["known_at"],terminal=True,
                    bucket_mode=b["bucket_mode"],events=b["token_events"],policy=availability,retry=b["retry"],recovery_windows=0,terminal_recovery_windows=cap,capture_terminal_delivery=True)
                compare_preterminal(b,other);d=recovery_decision(b["conditional"][1],other["conditional"][1]);recoveries.append(dict(index=i,receipt=d,row=other))
                if d["adopted"]:fit[i]=other
        assert _identity(c)==anchor
        bank,admission=fit_bank(c,fit);selected=[];protected=[];update=None
        if bank is not None:
            X,Y,T,selected,protected=bank
            update=apply_sparse_terminal_margin(c,policy=POLICY,X=X,Y=Y,T=T,bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
        a=dict(cap=cap,fit=fit,admission=admission,selected=selected,protected=protected,update=update,recoveries=recoveries);attempts.append(a)
        print("base_cap",cap,"admission",admission,"fit",len(selected),"T",len(protected),"certificate",None if update is None else update["status"],flush=True)
        if update is not None and update["status"] in ("certified_feasible","already_satisfied"):return attempts,cap
        assert _identity(c)==anchor
    return attempts,None

def run(seed,variant,*,availability_mode="epistemic_split_source"):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed,variant)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE)
    availability=AvailabilityPolicy(availability_mode,1.)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick)
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["native-temporal-coverage-v1",seed,manifest]),disposable=True)
        assert len(index.bindings)==40
        W0=c.spiking_language_loop.w_projector.detach().clone();start_state=c.export_runtime_state()
        base=collect_train(c,index,keys,end,availability);train,chosen=select_train(c,index,keys,end,availability,anchor,source,base)
        W1=c.spiking_language_loop.w_projector.detach().clone();trained=_identity(c);base_state=c.export_runtime_state()
        eos=c.eos_token_id;halt=c.encode_text("halt")[0];next_id=c.encode_text("next")[0]
        pre=capture_rows(c,index,keys,end,availability,trained,TRAIN_KEYS,train_only=True,worlds=WORLDS)
        chosen_attempt=train[-1];credit=None;banks={};refusal_guard=None
        if chosen is not None:
            bank,_=fit_bank(c,chosen_attempt["fit"]);assert bank is not None
            X,Y,T,fit_ids,protected=bank;assert fit_ids==chosen_attempt["selected"] and protected==chosen_attempt["protected"]
            A,B,credit=temporal_coverage_banks(W1,X,Y,T,pre,eos);banks=dict(asymmetric=A,balanced=B)
            banks,refusal_guard=protect_completed_refusals(W1,X,Y,banks,pre,eos,halt,fit_cap=96)
            print(seed,"coverage",credit["added"],credit["order"],credit["distinct_selected_triplet_targets"],[(x["key"],x["status"]) for x in credit["triplets"]],"guard",refusal_guard["added"],"total",refusal_guard["total_fit_rows"],flush=True)
        arms={}
        for name in ("asymmetric","balanced"):
            update=None;after=None;guard=None;accepted=False;candidate=W1.clone();reason="base_not_certified";candidate_anchor=None;alias=None
            if credit is not None:
                if not refusal_guard["capacity_admitted"]:reason="common_refusal_guard_capacity"
                elif name=="balanced" and not credit["changed"]:alias="asymmetric";reason="identical_asymmetric_bank"
                elif not (credit["asymmetric"]["signal"] if name=="asymmetric" else credit["balanced_signal"]):reason="no_new_staged_margin_violation"
                else:
                    XX,YY,TT=banks[name];assert torch.equal(XX[:len(X)],X) and torch.equal(YY[:len(Y)],Y) and torch.equal(TT,T)
                    c.load_runtime_state(start_state,remove_missing_attributes=True);assert _identity(c)==anchor
                    update=apply_sparse_terminal_margin(c,policy=POLICY,X=XX,Y=YY,T=TT,bank_sha256=data_sha256([XX,YY,TT]),anchor_sha256=anchor,source_sha256=source,disposable=True)
                    candidate=c.spiking_language_loop.w_projector.detach().clone();candidate_anchor=_identity(c);reason="candidate_"+update["status"]
                    if update["status"] in ("certified_feasible","already_satisfied"):
                        after=capture_rows(c,index,keys,end,availability,candidate_anchor,TRAIN_KEYS,train_only=True,worlds=WORLDS)
                        guard=train_guard(pre,after,eos,halt,next_id,expanded=True)
                        accepted=guard["admitted"];reason="admitted_train_guard" if accepted else "rejected_train_guard"
                    c.load_runtime_state(base_state,remove_missing_attributes=True);assert _identity(c)==trained
            arms[name]=dict(update=update,train_after=after,guard=guard,accepted=accepted,candidate_projector=candidate.tolist(),
                            candidate_anchor=candidate_anchor,selection_reason=reason,alias=alias,held_after=None,
                            selected_projector_sha256=data_sha256(candidate if accepted else W1))
            print(seed,name,reason,update and update["status"],guard,flush=True)
        # Both independent decisions before first held trial.
        held=capture_rows(c,index,keys,end,availability,trained,HELD_KEYS,worlds=WORLDS)
        for name,a in arms.items():
            if a["accepted"]:
                candidate=torch.tensor(a["candidate_projector"],dtype=torch.float32)
                with torch.no_grad():c.spiking_language_loop.w_projector.copy_(candidate)
                assert _identity(c)==a["candidate_anchor"]
                a["held_after"]=capture_rows(c,index,keys,end,availability,a["candidate_anchor"],HELD_KEYS,worlds=WORLDS)
                c.load_runtime_state(base_state,remove_missing_attributes=True);assert _identity(c)==trained
            if a["alias"]:a["selected_projector_sha256"]=arms[a["alias"]]["selected_projector_sha256"]
        for label,rs in (("baseline",held),*((k,a["held_after"]) for k,a in arms.items())):
            if rs is not None:print(seed,label,[(r["key"],r["world"],r["arms"]["learned_phase_aligned"]["outcome"]["raw_output"],r["arms"]["learned_phase_aligned"]["outcome"]["finish_reason"]) for r in rs],flush=True)
        return dict(seed=seed,fixture_variant=variant,availability_mode=availability_mode,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,specs=specs,
                    anchor=trained,pre_fit_anchor=anchor,initial_restored=True,start_projector=W0.tolist(),projector=W1.tolist(),projector_sha256=data_sha256(W1),
                    eos_id=eos,halt_id=halt,retry_id=next_id,train_attempts=train,chosen_train_cap=chosen,
                    train_before=pre,credit=credit,refusal_guard=refusal_guard,held_before=held,arms=arms)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,required=True);p.add_argument("--fixture-variant",choices=("standard","alternate_labels"),required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--availability-mode",choices=("epistemic_split_source","epistemic_simplex_source"),default="epistemic_split_source");a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=run(a.seed,a.fixture_variant,availability_mode=a.availability_mode)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_TEMPORAL_COVERAGE_CREDIT",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
