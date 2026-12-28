#!/usr/bin/env python3
"""V626: shared-B4 native replay ablation, EOS freeze and exact column swaps."""
from __future__ import annotations
import argparse,json,sys
from dataclasses import replace
from pathlib import Path
from functools import partial
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_open_role_continual_v613 import run
from tools.probes.native_split_local_v619 import REFUSAL,U_TRAIN,U_HELD,memory_pin
from tools.probes.native_full_vocab_retention import digest,training_arrays
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.native_margin_geometry_v597 import save_features
from tools.probes.deep_research.native_split_local_projector import scoped_split_projector
from tools.probes.deep_research.native_refusal_ablation import replay_conditions,replace_exact_eos,replace_exact_projector

@torch.no_grad()
def full_score_drift(X,w,initial):
    X=X.double();n=w.shape[1];m=0.
    for j in range(0,n,2048):
        m=max(m,float((X@w[:,j:j+2048].double()-X@initial[:,j:j+2048].double()).abs().max()))
    return m

def protocol(*,core,ids,train_A,Bfacts,Aheld,Bheld,learn,evaluate,cache,state,save,archive_base,spans):
    loop=core.spiking_language_loop
    old_flags=(loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled)
    loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True
    def pair(src,prompt,answer):return TokenizedDialogPair(src,core.encode_text(prompt),core.encode_text(answer))
    Bpairs=[pair("IUPAC:replay",f.prompt,f.answer) for f in Bfacts]
    Apairs=[pair("IUPAC:replay",f.prompt,f.answer) for key,f in train_A if key.endswith("-0")]
    Upairs=[pair("research:refusal_input_lesson",p,REFUSAL) for p in U_TRAIN]
    AB=[p for pair2 in zip(Apairs,Bpairs,strict=True) for p in pair2]
    train_prompts={tuple(p.stimulus_ids) for p in AB+Upairs}
    held_prompts={tuple(core.encode_text(c.prompt)) for c in Aheld+Bheld+U_HELD}
    if train_prompts&held_prompts:raise RuntimeError("train/heldout overlap")
    old_captures=[];pin0=digest(core)
    for k,f in train_A:
        xs,ys,r=capture_sequence(core,f,ids,cache,query_mode="phase");r["key"]=k;old_captures.append((xs,ys,r))
        if digest(core)!=pin0:raise RuntimeError("base teacher trace owner rollback failed")
    X,y=training_arrays(old_captures)
    state["base_trace"]=dict(rows=len(y),receipts=[r[2] for r in old_captures],capture_ticks=sum(r[2]["physical_ticks"] for r in old_captures))
    state["base_archive"]=save_features(archive_base.with_name(archive_base.stem+"-base.npz"),X,y,state["base_trace"]["receipts"],data_sha256(loop.w_projector));save()
    # Capture wide rows even for base; all spans use same post-capture owner.
    forms=("For element {n}, provide the chemical symbol.","Give the symbol of the chemical element with atomic number {n}.")
    extra=[(key+"-wide-"+str(i),replace(f,prompt=form.format(n=f.key[0]))) for key,f in train_A if key.endswith("-0") for i,form in enumerate(forms)]
    extra_ids={tuple(core.encode_text(f.prompt)) for _,f in extra}
    seen_train={tuple(core.encode_text(f.prompt)) for _,f in train_A}|train_prompts
    if len(extra_ids)!=len(extra) or extra_ids & (held_prompts|seen_train):
        raise RuntimeError("expanded trace training/heldout overlap")
    pin_wide=digest(core);extended=list(old_captures)
    for k,f in extra:
        xs,ys,r=capture_sequence(core,f,ids,cache,query_mode="phase");r["key"]=k;extended.append((xs,ys,r))
        if digest(core)!=pin_wide:raise RuntimeError("wide capture owner rollback failed")
    wide,wy=training_arrays(extended)
    state["wide_trace"]=dict(rows=len(wy),receipts=[r[2] for r in extended],capture_ticks=sum(r[2]["physical_ticks"] for r in extended),
                             extra_prompts=[f.prompt for _,f in extra],base_rows=len(y))
    state["wide_archive"]=save_features(archive_base.with_name(archive_base.stem+"-wide.npz"),wide,wy,state["wide_trace"]["receipts"],data_sha256(loop.w_projector));save()
    initial=core.export_runtime_state();initial_pin=data_sha256(initial);initial_anchor=digest(core);mem=memory_pin(core)
    W0=loop.w_projector.detach().clone();norms=W0.double().norm(dim=0).cpu()
    eos=loop.token_to_col[core.eos_token_id]
    def check_restore(snapshot,pin,anchor):
        core.load_runtime_state(snapshot,remove_missing_attributes=True)
        if digest(core)!=anchor or data_sha256(snapshot)!=pin or memory_pin(core)!=mem:raise RuntimeError("same owner rollback failure")
    def evaluate_all():return dict(A=evaluate(Aheld,cache),B=evaluate(Bheld,cache),U=evaluate(U_HELD,cache,max_tokens=8))
    def wave(pairs):
        learn(True);tick=int(core.chemistry.tick)
        report=core.train_wave_with_neuromodulator_reward(list(pairs),training_modules=["spiking"],query_preparation_mode="phase",mesh_recovery_extra_windows=1)
        if memory_pin(core)!=mem:raise RuntimeError("replay changed source memory")
        end=int(core.chemistry.tick);learn(False)
        return dict(physical_ticks=end-tick,actual_updates=report["spiking_token_updates"],
                  spiking_eventless_tokens=report.get("spiking_eventless_tokens"),pair_receipts=report["pair_training_statuses"],memory_unchanged=True)
    def lesson_id(p):return data_sha256((p.source_dataset,p.stimulus_ids,p.response_ids))
    conditions=replay_conditions(AB,Upairs)
    state["ablation_protocol"]=dict(spans=list(spans),initial_anchor=initial_anchor,source_memory_sha=mem,source_radius_W_sha=data_sha256(W0),
        B_waves=4,conditions=[dict(name=c.name,freeze_eos=c.freeze_eos,lesson_ids=[lesson_id(p) for p in c.lessons],
        sources=[p.source_dataset for p in c.lessons],pairs=len(c.lessons)) for c in conditions],
        lessons=dict(AB=len(AB),U=len(Upairs)),refusal_training_prompts=U_TRAIN,
        refusal_heldout=[dict(case_id=c.case_id,prompt=c.prompt,accepted=c.accepted) for c in U_HELD],
        probes=["final_with_B4_EOS","B4_with_final_EOS","final_with_B4_W"])
    state["panels"]={};save()
    def audit_writes(rows,w,before,freeze=False):
        changed=set()
        for r in rows:
            l=r.get("local")
            if not l:continue
            allowed={l["target"],l["eos"]}|{int(c) for c in l.get("all_rival_steps",{})}
            if not set(l["actual_columns"])<=allowed:raise RuntimeError("write outside actual teacher/rival receipts")
            if freeze and (eos in l["actual_columns"] or l["eos_step"]!=0):raise RuntimeError("frozen EOS write")
            changed.update(l["actual_columns"])
        for j in range(0,w.shape[1],2048):
            cols=[k for k in range(j,min(j+2048,w.shape[1])) if k not in changed]
            if cols and not torch.equal(w[:,cols],before[:,cols]):raise RuntimeError("undeclared exact projector mutation")
        if freeze and not torch.equal(w[:,eos],before[:,eos]):raise RuntimeError("frozen EOS changed")
        return dict(changed_columns=sorted(changed),untouched_columns_exact=w.shape[1]-len(changed))
    for span in spans:
        features=X if span=="base" else wide
        check_restore(initial,initial_pin,initial_anchor)
        loop=core.spiking_language_loop
        p=dict(protected_rows=len(features),B4={},arms={},counterfactuals={});state["panels"][span]=p;save()
        # Shared actual B4 training. No branch repeats B4; matched snapshot.
        b4summary={};b4waves=[]
        with scoped_split_projector(loop,core.eos_token_id,source_norms=norms,orthogonal_features=features,
                                    orthogonal_summary=b4summary,audit_support=True,competition="waterfill") as rec:
            for _ in range(4):b4waves.append(wave(Bpairs))
            b4rows=list(rec)
        p["B4"]=dict(result=evaluate_all(),replay=b4waves,local_receipts=b4rows,certificate=b4summary,
                    audit=audit_writes(b4rows,loop.w_projector,W0),final_W_sha256=data_sha256(loop.w_projector))
        b4=core.export_runtime_state();b4pin=data_sha256(b4);b4anchor=digest(core);W4=loop.w_projector.detach().clone();E4=W4[:,eos].clone()
        p["B4"]["owner_anchor"]=b4anchor;p["B4"]["EOS_sha256"]=data_sha256(E4);save()
        final_eos=None
        for cond in conditions:
            check_restore(b4,b4pin,b4anchor);loop=core.spiking_language_loop
            summary={}
            with scoped_split_projector(loop,core.eos_token_id,source_norms=norms,orthogonal_features=features,
                                        orthogonal_summary=summary,audit_support=True,competition="waterfill",freeze_eos=cond.freeze_eos) as rec:
                r=wave(cond.lessons);rows=list(rec)
            drift=full_score_drift(features,loop.w_projector,W0)
            if drift>2e-6:raise RuntimeError("cumulative original pinned score drift")
            p["arms"][cond.name]=dict(result=evaluate_all(),replay=[r],local_receipts=rows,certificate=summary,
                audit=audit_writes(rows,loop.w_projector,W4,cond.freeze_eos),original_score_max_abs_drift=drift,
                final_W_sha256=data_sha256(loop.w_projector),same_owner_anchor=b4anchor,
                EOS_sha256=data_sha256(loop.w_projector[:,eos]),EOS_delta_norm=float((loop.w_projector[:,eos]-E4).double().norm()))
            save()
            if cond.name=="AB_then_U":
                final_eos=loop.w_projector[:,eos].detach().clone();fpin=digest(core)
                kw=dict(evaluate=evaluate_all,pin=lambda:digest(core),physiology_pin=lambda:digest(core,omit_W=True))
                p["counterfactuals"]["final_with_B4_EOS"]=dict(result=replace_exact_eos(loop.w_projector,eos,E4,**kw),
                    source_eos_sha256=data_sha256(E4),owner_restored=digest(core)==fpin)
                p["counterfactuals"]["final_with_B4_W"]=dict(result=replace_exact_projector(loop.w_projector,W4,**kw),
                    source_W_sha256=data_sha256(W4),owner_restored=digest(core)==fpin)
                save()
        if final_eos is None:raise RuntimeError("mixed EOS source missing")
        check_restore(b4,b4pin,b4anchor);loop=core.spiking_language_loop
        p["counterfactuals"]["B4_with_final_EOS"]=dict(result=replace_exact_eos(loop.w_projector,eos,final_eos,
            evaluate=evaluate_all,pin=lambda:digest(core),physiology_pin=lambda:digest(core,omit_W=True)),
            source_eos_sha256=data_sha256(final_eos),owner_restored=digest(core)==b4anchor)
        p["B4_anchor_restored"]=digest(core)==b4anchor;save()
        del b4,W4,E4,final_eos
    check_restore(initial,initial_pin,initial_anchor);loop=core.spiking_language_loop
    loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled=old_flags
    state["ablation_anchor_restored"]=True;save()

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6091]);p.add_argument("--spans",nargs="+",choices=("base","wide"),default=["base","wide"])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,local_protocol=partial(protocol,archive_base=path,spans=a.spans))
        d=json.loads(path.read_text());print(seed,d["status"],{k:{n:{x:v["completed_correct"] for x,v in g["result"].items()} for n,g in p["arms"].items()} for k,p in d.get("panels",{}).items()},flush=True)
if __name__=="__main__":main()
