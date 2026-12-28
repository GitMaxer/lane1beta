"""Actual TRAIN first-token credit from phase-aligned physical retries (CXVII).

Frozen source and continuation cap2. Extend original cumulative W0-relative
bank, same original terminal guards and radius, then accept only a full
certificate and no per-case TRAIN native regression. Held is evaluation only.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import torch

from tools.probes.cam_epistemic_transfer_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect_split,fit_bank
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_native_retry_controller_probe import WORLDS
from tools.probes.cam_native_retry_bank_probe import ARMS
from tools.probes.cam_post_token_recovery_probe import select_train
from tools.probes.cam_source_pair_credit_probe import observe
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,apply_sparse_terminal_margin
from ziwago.research.cam_post_token_recovery import PostTokenRecoveryPolicy
from ziwago.research.cam_staged_source_credit import extend_staged_bank,train_guard,_check_observation,margin_row
from ziwago.research.cam_native_retry_controller import NativeRetryPolicy,run_native_retry
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

REFERENCE={1283:"standard",1463:"alternate_labels",1471:"alternate_labels"}
CAP=PostTokenRecoveryPolicy(2,5)
POLICY=SparseTerminalPolicy(outer_rounds=12,inner_iterations=2048,polish_rounds=4,fit_cap=48)

def read_reference(seed):
    if seed not in REFERENCE:return None
    p=Path(__file__).resolve().parents[2]/"docs/archive/cam_phase116_post_token_reference_2026-12-28.json.gz"
    buf=gzip.decompress(p.read_bytes());f=next(x for x in json.loads(buf)["fixtures"] if x["seed"]==seed)
    return dict(sha256=hashlib.sha256(buf).hexdigest(),W0=f["start_projector"],W1=f["projector"],rows=f["arms"]["cap2"]["rows"],cap=f["chosen_train_cap"])

def capture_rows(c,index,keys,end,availability,anchor,which,*,train_only=False,worlds=WORLDS):
    rows=[];next_id=c.encode_text("next")[0];W=c.spiking_language_loop.w_projector.detach().clone()
    for j in which:
        for world,v,events in worlds:
            cutoff=0 if world=="future" else end
            prompt=f"cuefam{j} corge";res=index.ledger.query(keys[j],valid_at=v,known_at=cutoff)
            arms={};observed={}
            for mode,dwell in ((("eligible","phase_aligned"),) if train_only else ARMS):
                with observe(c,capture_delivery=True) as captured:
                    a=run_native_retry(c,index,keys[j],valid_at=v,known_at=cutoff,prompt=prompt,next_token_id=next_id,
                        policy=NativeRetryPolicy(mode=mode,first_events=events,recovery_windows=1,availability=availability,retry_dwell=dwell,post_token_recovery=CAP),
                        anchor_sha256=anchor,source_sha256=runtime_source_sha256(),disposable=True)
                name=mode+"_"+dwell
                assert _identity(c)==anchor
                split=len(a["first"]["free"]["raw_decisions"])
                o=dict(first=captured[:split],second=captured[split:] if a["second"] is not None else None)
                assert a["second"] is not None or len(captured)==split
                for s in ("first","second"):
                    if a[s] is not None:_check_observation(W,a[s],o[s])
                arms[name]=a;observed[name]=o
            if not train_only:
                assert len({data_sha256(a["first"]) for a in arms.values()})==1
                assert len({data_sha256(a["second"]) for a in arms.values() if a["second"] is not None})<=1
            rows.append(dict(key=j,world=world,expected=res.value if res.status=="known" else None,
                            target=c.encode_text(res.value)[0] if res.status=="known" else None,arms=arms,observed=observed))
    return rows

def compare_reference(rows,old):
    differences=[]
    def walk(x,y,path):
        if type(x) is not type(y):differences.append(dict(path=path,before_type=type(y).__name__,after_type=type(x).__name__));return
        if isinstance(x,dict):
            if x.keys()!=y.keys():differences.append(dict(path=path,before_keys=sorted(y),after_keys=sorted(x)));return
            for k in y:walk(x[k],y[k],path+[k])
        elif isinstance(x,list):
            if len(x)!=len(y):differences.append(dict(path=path,before_len=len(y),after_len=len(x)));return
            for i,(u,v) in enumerate(zip(x,y,strict=True)):walk(u,v,path+[i])
        elif x!=y:differences.append(dict(path=path,before=y,after=x))
    for a,b in zip(rows,old,strict=True):
        assert (a["key"],a["world"],a["expected"],a["target"])==(b["key"],b["world"],b["expected"],b["target"])
        for name in a["arms"]:
            x={k:v for k,v in a["arms"][name].items() if k!="source_sha256"}
            y={k:v for k,v in b["arms"][name].items() if k!="source_sha256"}
            walk(json.loads(json.dumps(x,allow_nan=False)),y,[a["key"],a["world"],name])
    return differences


def run(seed,variant):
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
        prior=read_reference(seed)
        if prior is not None:
            assert REFERENCE[seed]==variant and chosen==prior["cap"] and W0.tolist()==prior["W0"] and W1.tolist()==prior["W1"]
        pre=capture_rows(c,index,keys,end,availability,trained,TRAIN_KEYS,train_only=True)
        selected=train[-1];update=None;after=None;guard=None;credit=None;accepted=False;candidate=W1.clone();reason="base_not_certified";candidate_anchor=None
        if chosen is not None:
            bank,admission=fit_bank(c,selected["fit"]);assert bank is not None
            X,Y,_,fit_ids,_=bank
            assert fit_ids==selected["selected"]
            row_map={(r["key"],r["world"]):r for r in selected["fit"]}
            T=torch.tensor([row_map[j,w]["conditional"][p]["feature"] for j,w,p in selected["protected"]],dtype=torch.float32)
            XX,YY,TT,credit=extend_staged_bank(W1,X,Y,T,pre,eos)
            print(seed,"train",chosen,"credit",[(d["key"],d["world"],d["stage"],round(d["margin"],4),round(d["eos_margin"],4),d["adopted"]) for d in credit["diagnostics"]],flush=True)
            reason="no_new_staged_margin_violation"
            if credit["signal"]:
                c.load_runtime_state(start_state,remove_missing_attributes=True);assert _identity(c)==anchor
                update=apply_sparse_terminal_margin(c,policy=POLICY,X=XX,Y=YY,T=TT,bank_sha256=data_sha256([XX,YY,TT]),anchor_sha256=anchor,source_sha256=source,disposable=True)
                candidate=c.spiking_language_loop.w_projector.detach().clone()
                candidate_anchor=_identity(c)
                reason="candidate_"+update["status"]
                if update["status"] in ("certified_feasible","already_satisfied"):
                    after=capture_rows(c,index,keys,end,availability,candidate_anchor,TRAIN_KEYS,train_only=True)
                    guard=train_guard(pre,after,eos,halt,next_id)
                    accepted=guard["admitted"]
                    reason="admitted_train_guard" if accepted else "rejected_train_guard"
                c.load_runtime_state(base_state,remove_missing_attributes=True);assert _identity(c)==trained
        print(seed,"selection",reason,credit and (credit["eligible"],credit["added"],credit["violations"]),update and update["status"],guard,flush=True)
        # All selection decisions complete before the FIRST held call.
        held=capture_rows(c,index,keys,end,availability,trained,HELD_KEYS)
        differences=None if prior is None else compare_reference(held,prior["rows"])
        if differences is not None:
            print(seed,"reference differences",len(differences),differences[:12],flush=True)
        held_after=None
        if accepted:
            # Reinstall exact already-certified W2 on same disposable
            # snapshot; no fitting or selection on held.
            with torch.no_grad():c.spiking_language_loop.w_projector.copy_(candidate)
            assert _identity(c)==candidate_anchor
            held_after=capture_rows(c,index,keys,end,availability,candidate_anchor,HELD_KEYS)
            c.load_runtime_state(base_state,remove_missing_attributes=True);assert _identity(c)==trained
        for label,rs in (("baseline",held),("candidate",held_after)):
            if rs is not None:print(seed,label,[(r["key"],r["world"],r["arms"]["learned_phase_aligned"]["outcome"]["raw_output"],r["arms"]["learned_phase_aligned"]["outcome"]["finish_reason"]) for r in rs],flush=True)
        return dict(seed=seed,fixture_variant=variant,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,
                    anchor=trained,pre_fit_anchor=anchor,initial_restored=True,start_projector=W0.tolist(),projector=W1.tolist(),projector_sha256=data_sha256(W1),
                    eos_id=eos,halt_id=halt,retry_id=next_id,train_attempts=train,chosen_train_cap=chosen,prior_reference=None if prior is None else dict(sha256=prior["sha256"],same_projector=True,same_reference_cap2=not differences,differences=differences),
                    train_before=pre,credit=credit,update=update,candidate_projector=candidate.tolist(),candidate_anchor=candidate_anchor,train_after=after,guard=guard,
                    accepted=accepted,selection_reason=reason,held_before=held,held_after=held_after,selected_projector_sha256=data_sha256(candidate if accepted else W1))
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,required=True);p.add_argument("--fixture-variant",choices=("standard","alternate_labels"),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=run(a.seed,a.fixture_variant)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_STAGED_SOURCE_CREDIT",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
