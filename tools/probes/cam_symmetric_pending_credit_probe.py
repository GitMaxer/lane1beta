"""Actual paired pending A/B source credit at exactly matched extra-row budget."""
import argparse,gzip,hashlib,json
from pathlib import Path
import torch

from tools.probes.cam_epistemic_transfer_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect_split,fit_bank
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_native_retry_controller_probe import WORLDS
from tools.probes.cam_post_token_recovery_probe import select_train
from tools.probes.cam_staged_source_credit_probe import capture_rows,compare_reference,POLICY
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_sparse_terminal_margin import apply_sparse_terminal_margin
from ziwago.research.cam_staged_source_credit import train_guard
from ziwago.research.cam_symmetric_pending_credit import paired_pending_banks
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

REFERENCE={1283:"standard",1463:"alternate_labels",1471:"alternate_labels"}
COVERAGE_WORLDS=WORLDS+(("pending_B",15,False),)

def prior_reference(seed):
    if seed not in REFERENCE:return None
    path=Path(__file__).resolve().parents[2]/"docs/archive/cam_phase117_staged_source_reference_2026-12-28.json.gz"
    buf=gzip.decompress(path.read_bytes());f=next(x for x in json.loads(buf)["fixtures"] if x["seed"]==seed)
    return dict(sha256=hashlib.sha256(buf).hexdigest(),W0=f["start_projector"],W1=f["projector"],rows=f["held_before"],cap=f["chosen_train_cap"])

def protect_completed_refusals(W,X,Y,banks,pre,eos,halt,*,fit_cap=48):
    """Common actual free refusal constraints on both matched source banks."""
    from ziwago.research.cam_staged_source_credit import _check_observation
    seen={(data_sha256(x),int(y)) for x,y in zip(X,Y,strict=True)}
    features=[];labels=[];ids=[]
    for r in pre:
        if r["target"] is not None:continue
        a=r["arms"]["eligible_phase_aligned"];st=a["first"];o=r["observed"]["eligible_phase_aligned"]["first"]
        if st["free"]["decision_ids"]!=[halt,eos] or not st["free"]["learned_eos"]:continue
        _check_observation(W,st,o)
        if len(o)!=2 or not all(q["eventful"] for q in o) or st["decision"]["status"]=="known" or st["decision"]["allowed_ids"] or o[0]["sources"] or st["cues"][0]["supported"]:
            raise ValueError("Invalid native completed refusal guard")
        for i,q in enumerate(o):
            target=halt if i==0 else eos
            assert q["prefix"]==([] if i==0 else [halt]) and q["argmax"]==target
            x=torch.tensor(q["feature"],dtype=torch.float32);y=q["vocab"].index(target);key=(data_sha256(x),y)
            if key in seen:continue
            seen.add(key);features.append(x);labels.append(y);ids.append(dict(key=r["key"],world=r["world"],position=i,target=target,feature_sha256=key[0]))
    G=len(ids);total=len(banks["asymmetric"][0])+G
    receipt=dict(added=G,total_fit_rows=total,capacity_admitted=total<=fit_cap,rows=ids)
    if total>fit_cap:return banks,receipt
    result={}
    for name,(XX,YY,TT) in banks.items():
        # Guard labels are halt/EOS, source additions are known content.
        assert not ({(data_sha256(x),int(y)) for x,y in zip(XX[len(X):],YY[len(Y):],strict=True)}&{(data_sha256(x),y) for x,y in zip(features,labels,strict=True)})
        result[name]=(torch.cat((XX,torch.stack(features))) if features else XX,torch.cat((YY,torch.tensor(labels,dtype=torch.long))) if labels else YY,TT)
    return result,receipt


def run(seed,variant,*,guarded_refusal=False):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed,variant=variant)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE)
    availability=AvailabilityPolicy("epistemic_split_source",1.)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick)
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["native-retry-controller",seed,manifest]),disposable=True)
        W0=c.spiking_language_loop.w_projector.detach().clone();start_state=c.export_runtime_state()
        base=collect_split(c,index,keys,TRAIN_KEYS,end,availability,capture_terminal_delivery=True)
        train,chosen=select_train(c,index,keys,end,availability,anchor,source,base)
        W1=c.spiking_language_loop.w_projector.detach().clone();trained=_identity(c);base_state=c.export_runtime_state()
        eos=c.eos_token_id;halt=c.encode_text("halt")[0];next_id=c.encode_text("next")[0]
        prior=prior_reference(seed)
        if prior is not None:
            assert REFERENCE[seed]==variant and chosen==prior["cap"] and W0.tolist()==prior["W0"] and W1.tolist()==prior["W1"]
        pre=capture_rows(c,index,keys,end,availability,trained,TRAIN_KEYS,train_only=True,worlds=COVERAGE_WORLDS)
        chosen_attempt=train[-1];credit=None;banks={};refusal_guard=None
        if chosen is not None:
            bank,_=fit_bank(c,chosen_attempt["fit"]);assert bank is not None
            X,Y,_,fit_ids,_=bank;assert fit_ids==chosen_attempt["selected"]
            row_map={(r["key"],r["world"]):r for r in chosen_attempt["fit"]}
            T=torch.tensor([row_map[j,w]["conditional"][p]["feature"] for j,w,p in chosen_attempt["protected"]],dtype=torch.float32)
            A,B,credit=paired_pending_banks(W1,X,Y,T,pre,eos);banks=dict(asymmetric=A,balanced=B)
            if guarded_refusal:
                banks,refusal_guard=protect_completed_refusals(W1,X,Y,banks,pre,eos,halt)
                print(seed,"common_refusal_guard",refusal_guard,flush=True)
            print(seed,"pairs",[(p["key"],p["status"],None if p["A"] is None else round(p["A"]["margin"],4),None if p["B"] is None else round(p["B"]["margin"],4)) for p in credit["pairs"]],"L",credit["added"],"changed",credit["changed"],flush=True)
        arms={}
        for name in ("asymmetric","balanced"):
            update=None;after=None;guard=None;accepted=False;candidate=W1.clone();reason="base_not_certified";candidate_anchor=None;alias=None
            if credit is not None:
                if refusal_guard is not None and not refusal_guard["capacity_admitted"]:
                    reason="common_refusal_guard_capacity"
                elif name=="balanced" and not credit["changed"]:
                    alias="asymmetric";reason="identical_asymmetric_bank"
                elif not (credit["asymmetric"]["signal"] if name=="asymmetric" else credit["balanced_signal"]):
                    reason="no_new_staged_margin_violation"
                else:
                    XX,YY,TT=banks[name];assert torch.equal(XX[:len(X)],X) and torch.equal(YY[:len(Y)],Y) and torch.equal(TT,T)
                    c.load_runtime_state(start_state,remove_missing_attributes=True);assert _identity(c)==anchor
                    update=apply_sparse_terminal_margin(c,policy=POLICY,X=XX,Y=YY,T=TT,bank_sha256=data_sha256([XX,YY,TT]),anchor_sha256=anchor,source_sha256=source,disposable=True)
                    candidate=c.spiking_language_loop.w_projector.detach().clone();candidate_anchor=_identity(c);reason="candidate_"+update["status"]
                    if update["status"] in ("certified_feasible","already_satisfied"):
                        after=capture_rows(c,index,keys,end,availability,candidate_anchor,TRAIN_KEYS,train_only=True,worlds=COVERAGE_WORLDS)
                        guard=train_guard(pre,after,eos,halt,next_id,symmetric=True)
                        accepted=guard["admitted"];reason="admitted_train_guard" if accepted else "rejected_train_guard"
                    c.load_runtime_state(base_state,remove_missing_attributes=True);assert _identity(c)==trained
            arms[name]=dict(update=update,train_after=after,guard=guard,accepted=accepted,candidate_projector=candidate.tolist(),
                            candidate_anchor=candidate_anchor,selection_reason=reason,alias=alias,held_after=None,
                            selected_projector_sha256=data_sha256(candidate if accepted else W1))
            print(seed,name,reason,update and update["status"],guard,flush=True)
        # Selection of BOTH arms complete before any held call.
        held=capture_rows(c,index,keys,end,availability,trained,HELD_KEYS)
        differences=None if prior is None else compare_reference(held,prior["rows"])
        if differences is not None:print(seed,"historical differences",len(differences),flush=True)
        for name,a in arms.items():
            if a["accepted"]:
                candidate=torch.tensor(a["candidate_projector"],dtype=torch.float32)
                with torch.no_grad():c.spiking_language_loop.w_projector.copy_(candidate)
                assert _identity(c)==a["candidate_anchor"]
                a["held_after"]=capture_rows(c,index,keys,end,availability,a["candidate_anchor"],HELD_KEYS)
                c.load_runtime_state(base_state,remove_missing_attributes=True);assert _identity(c)==trained
            if a["alias"]:
                # No distinct write or held rollout for an identical row set.
                a["selected_projector_sha256"]=arms[a["alias"]]["selected_projector_sha256"]
        for label,rs in (("baseline",held),*((k,a["held_after"]) for k,a in arms.items())):
            if rs is not None:print(seed,label,[(r["key"],r["world"],r["arms"]["learned_phase_aligned"]["outcome"]["raw_output"],r["arms"]["learned_phase_aligned"]["outcome"]["finish_reason"]) for r in rs],flush=True)
        return dict(seed=seed,fixture_variant=variant,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,
                    anchor=trained,pre_fit_anchor=anchor,initial_restored=True,start_projector=W0.tolist(),projector=W1.tolist(),projector_sha256=data_sha256(W1),
                    eos_id=eos,halt_id=halt,retry_id=next_id,train_attempts=train,chosen_train_cap=chosen,
                    prior_reference=None if prior is None else dict(sha256=prior["sha256"],same_projector=True,same_reference_cap2=not differences,differences=differences),
                    train_before=pre,credit=credit,refusal_guard=refusal_guard,study="common_refusal_guard" if guarded_refusal else "matched",held_before=held,arms=arms)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,required=True);p.add_argument("--fixture-variant",choices=("standard","alternate_labels"),required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--guarded-refusal",action="store_true");a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=run(a.seed,a.fixture_variant,guarded_refusal=a.guarded_refusal)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_SYMMETRIC_PENDING_CREDIT",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
