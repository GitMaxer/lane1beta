#!/usr/bin/env python3
"""Actual native local consolidation from same hippocampus-first acquired owner."""
from __future__ import annotations
import argparse,contextlib,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_open_role_continual_v613 import run
from tools.probes.native_full_vocab_retention import digest
from tools.probes.deep_research.native_split_local_projector import scoped_split_projector

REFUSAL="I don't know."
# Explicit training lessons, not source facts; inputs known to be outside this
# panel or ambiguous. Disjoint held-out unknown and ambiguous cases below.
U_TRAIN=tuple(f"What is the chemical symbol for element {n}?" for n in (3,5,7,9,15,17))+(
    "Element 113 and element 20: give one chemical symbol.",
    "Element 115 and element 29: give one chemical symbol.",
    "What is the chemical symbol for element 117 and element 35?",
    "What is the chemical symbol for element 118 and element 47?")
U_HELD=tuple(GenerationCase(f"U-{n}","unknown_source",f"Which chemical symbol is assigned to atomic number {n}?",(REFUSAL,)) for n in (2,8,10,26,52,79))+tuple(
    GenerationCase(f"amb-{a}-{b}","ambiguous_role",f"What chemical symbol belongs to element {a} and element {b}?",(REFUSAL,)) for a,b in
    ((113,29),(114,35),(115,47),(116,53),(117,82),(118,20)))

def memory_pin(core):
    h=core.life.hippo.episodic;d=h.vsa_dht
    return data_sha256((h.episodes,d.episode_slot_codes,d.episodes_vsa,d.next_ep_id))

def protocol(*,core,ids,train_A,Bfacts,Aheld,Bheld,learn,evaluate,cache,state,save,guarded_only=False,staged_only=False,orthogonal_only=False,retraction_only=False,competition_only=False,waterfill_only=False,archive_path=None):
    loop=core.spiking_language_loop
    # Encode training prompts first; tokenizer cache is part of native state.
    # This operation is identical and outside the arm admission.
    def pair(src,prompt,answer):return TokenizedDialogPair(src,core.encode_text(prompt),core.encode_text(answer))
    Bpairs=[pair("IUPAC:replay",f.prompt,f.answer) for f in Bfacts]
    Apairs=[pair("IUPAC:replay",f.prompt,f.answer) for key,f in train_A if key.endswith("-0")]
    Upairs=[pair("research:refusal_input_lesson",p,REFUSAL) for p in U_TRAIN]
    train_prompts={tuple(p.stimulus_ids) for p in Bpairs+Apairs+Upairs}
    held_prompts={tuple(core.encode_text(c.prompt)) for c in Aheld+Bheld+U_HELD}
    if train_prompts&held_prompts:raise RuntimeError("local consolidation train/heldout overlap")
    old_flags=(loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled)
    # Same exact initial flags in both arms. Isolate actual native projector
    # learning from representation/mesh encoder update pathways; whole
    # physiology still advances through actual native SLL credit.
    loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True
    protected=None;protected_targets=None;wide_protected=None
    if guarded_only or orthogonal_only or retraction_only or competition_only or waterfill_only:
        from tools.probes.native_source_margin_v596 import capture_sequence
        from tools.probes.native_full_vocab_retention import training_arrays
        pin0=digest(core);captures=[]
        for k,f in train_A:
            xs,ys,r=capture_sequence(core,f,ids,cache,query_mode="phase");r["key"]=k;captures.append((xs,ys,r))
            if digest(core)!=pin0:raise RuntimeError("guard trace owner rollback failed")
        protected,y=training_arrays(captures);protected_targets=torch.tensor([loop.token_to_col[t] for t in y],dtype=torch.long)
        state["guard_actual_A_trace"]=dict(rows=len(y),feature_sha256=data_sha256(protected),target_sha256=data_sha256(protected_targets),
            capture_ticks=sum(r[2]["physical_ticks"] for r in captures),receipts=[r[2] for r in captures],training_only=True);save()
        if orthogonal_only or retraction_only or competition_only or waterfill_only:
            from tools.probes.native_margin_geometry_v597 import save_features
            state["orthogonal_A_trace_archive"]=save_features(archive_path,protected,y,
                    state["guard_actual_A_trace"]["receipts"],data_sha256(loop.w_projector));save()
        if waterfill_only:
            from dataclasses import replace
            forms=("For element {n}, provide the chemical symbol.",
                   "Give the symbol of the chemical element with atomic number {n}.")
            extras=[(key+"-wide-"+str(i),replace(f,prompt=form.format(n=f.key[0])))
                    for key,f in train_A if key.endswith("-0") for i,form in enumerate(forms)]
            extra_ids={tuple(core.encode_text(f.prompt)) for _,f in extras}
            seen_train={tuple(core.encode_text(f.prompt)) for _,f in train_A}|train_prompts
            if len(extra_ids)!=len(extras) or extra_ids & (held_prompts|seen_train):
                raise RuntimeError("expanded trace training/heldout overlap")
            # All arms see the same post-capture owner; captures are restored
            # and never train or write sources. Only wide arm uses extra rows.
            pin_wide=digest(core);extended=list(captures)
            for k,f in extras:
                xs,ys,r=capture_sequence(core,f,ids,cache,query_mode="phase");r["key"]=k;extended.append((xs,ys,r))
                if digest(core)!=pin_wide:raise RuntimeError("expanded trace owner rollback failed")
            wide_protected,wy=training_arrays(extended)
            state["wide_actual_A_trace"]=dict(rows=len(wy),base_rows=len(y),extra_prompts=[dict(key=k,prompt=f.prompt) for k,f in extras],
                feature_sha256=data_sha256(wide_protected),capture_ticks=sum(r[2]["physical_ticks"] for r in extended),
                receipts=[r[2] for r in extended],training_only=True)
            wide_path=archive_path.with_name(archive_path.name.replace("-A_post-features","-A_post-wide-features"))
            state["wide_A_trace_archive"]=save_features(wide_path,wide_protected,wy,state["wide_actual_A_trace"]["receipts"],data_sha256(loop.w_projector));save()
    snapshot=core.export_runtime_state();pin=data_sha256(snapshot);anchor=digest(core);mem=memory_pin(core)
    arms=("paired","fixed_k","waterfill","waterfill_wide") if waterfill_only else (("target","rival","paired") if competition_only else (("orthogonal","retracted") if retraction_only else (("split","orthogonal") if orthogonal_only else (("staged",) if staged_only else (("split","guarded") if guarded_only else ("stock","split"))))))
    state["local_protocol"]=dict(arms=list(arms),B_replay_doses=[1,4],mixed_replay_after_B=1,
          staged_plan=["content_only","content_only","content_only","termination_only","both"] if staged_only else None,
          B_pairs=len(Bpairs),A_pairs=len(Apairs),refusal_pairs=len(Upairs),refusal_text=REFUSAL,
          refusal_training_prompts=U_TRAIN,refusal_heldout=[dict(case_id=c.case_id,prompt=c.prompt,accepted=c.accepted) for c in U_HELD],
          stock_projection_flags=dict(representation=False,mesh_synapse=False,projector=True),same_owner_anchor=anchor,source_memory_sha=mem)
    state["local_arms"]={}
    if competition_only or waterfill_only:state["local_protocol"]["competition_joint_content_budget"]="gain times projected feature norm; equal pair gain/sqrt(2)"
    if waterfill_only:state["local_protocol"]["max_rivals"]=8
    def evaluate_all():
        return dict(A=evaluate(Aheld,cache),B=evaluate(Bheld,cache),U=evaluate(U_HELD,cache,max_tokens=8))
    def wave(pairs):
        tick=int(core.chemistry.tick)
        report=core.train_wave_with_neuromodulator_reward(pairs,training_modules=["spiking"],
                      query_preparation_mode="phase",mesh_recovery_extra_windows=1)
        if memory_pin(core)!=mem:raise RuntimeError("readout-only replay changed native source inventory/payload")
        end=int(core.chemistry.tick)
        return dict(physical_ticks=end-tick,actual_updates=report["spiking_token_updates"],
                  spiking_eventless_tokens=report.get("spiking_eventless_tokens"),
                  pair_receipts=report["pair_training_statuses"],memory_unchanged=True)
    state["local_baseline_U"]=evaluate(U_HELD,cache,max_tokens=8);save()
    for arm in arms:
        core.load_runtime_state(snapshot,remove_missing_attributes=True)
        if digest(core)!=anchor or data_sha256(snapshot)!=pin or memory_pin(core)!=mem:
            raise RuntimeError("local matched arm anchor drift")
        loop=core.spiking_language_loop
        W_before=loop.w_projector.detach().clone()
        all_rows=[];state["local_arms"][arm]=dict(stages={});save()
        source_norms=loop.w_projector.detach().double().norm(dim=0).cpu() if arm=="staged" else None
        orthogonal_summary={}
        manager=(scoped_split_projector(loop,core.eos_token_id,protected_features=protected if arm=="guarded" else None,
                  protected_targets=protected_targets if arm=="guarded" else None,
                  orthogonal_features=wide_protected if arm=="waterfill_wide" else (protected if arm in ("orthogonal","retracted","target","rival","paired","fixed_k","waterfill") else None),
                  orthogonal_summary=orthogonal_summary if arm in ("orthogonal","retracted","target","rival","paired","fixed_k","waterfill","waterfill_wide") else None,
                  retract=arm=="retracted",audit_support=retraction_only or competition_only or waterfill_only,competition=("waterfill" if arm=="waterfill_wide" else arm) if competition_only or waterfill_only else None)
                  if arm in ("split","guarded","orthogonal","retracted","target","rival","paired","fixed_k","waterfill","waterfill_wide") else contextlib.nullcontext([]))
        with manager as receipts:
            def teach(pairs,mode="both"):
                learn(True)
                if arm=="staged":
                    with scoped_split_projector(loop,core.eos_token_id,mode=mode,source_norms=source_norms) as observed:
                        w=wave(pairs)
                    receipts.extend(observed)
                else:w=wave(pairs)
                learn(False);all_rows.append(w)
            for n in range(1,5):
                teach(Bpairs,("content_only" if n<=3 else "termination_only") if arm=="staged" else "both")
                if n in (1,4):
                    state["local_arms"][arm]["stages"][f"B{n}"]=dict(result=evaluate_all(),replay=list(all_rows),
                             local_receipts=list(receipts));save()
            # Fixed balanced source replay + supervised refusals; never use
            # target/heldout examples from a prior evaluation to tune dose.
            mixed=[p for pair2 in zip(Apairs,Bpairs,strict=True) for p in pair2]+Upairs
            teach(mixed)
            state["local_arms"][arm]["stages"]["mixed_refusal"]=dict(result=evaluate_all(),
                       replay=list(all_rows),local_receipts=list(receipts));save()
        if arm in ("orthogonal","retracted","target","rival","paired","fixed_k","waterfill","waterfill_wide"):
            if not orthogonal_summary:raise RuntimeError("orthogonal full-score certificate missing")
            state["local_arms"][arm]["orthogonal_summary"]=orthogonal_summary
        if arm in ("split","guarded","staged","orthogonal","retracted","target","rival","paired","fixed_k","waterfill","waterfill_wide"):
            # The only columns permitted: actual teacher tokens (incl EOS),
            # not a whitelist for inference, validated over the entire W.
            supported={loop.token_to_col[t] for p in Bpairs+Apairs+Upairs for t in p.response_ids}
            supported.add(loop.token_to_col[core.eos_token_id])
            if competition_only or waterfill_only:
                observed=set();written=set()
                for r in receipts:
                    local=r.get("local")
                    if not local:continue
                    rival=local.get("competitive_rival");allowed={local["target"],local["eos"]}
                    if rival is not None:
                        if local["role"]!="CONTINUE" or rival in allowed:raise RuntimeError("invalid measured rival receipt")
                        observed.add(rival)
                        if arm!="target":allowed.add(rival)
                        if rival in local["actual_columns"]:written.add(rival)
                    plan=local.get("multi_plan")
                    if plan is not None:
                        chosen=set(plan["selected_rivals"])
                        request={int(c) for c in local["all_rival_steps"]}
                        if len(chosen)>8 or request-chosen or chosen&{local["target"],local["eos"]}:
                            raise RuntimeError("invalid multi-rival receipt")
                        observed.update(chosen);allowed.update(request);written.update(request&set(local["actual_columns"]))
                    if not set(local["actual_columns"])<=allowed:raise RuntimeError("unapproved dynamic column write")
                if arm=="target" and written:raise RuntimeError("target-only changed rival")
                state["local_arms"][arm]["rival_observed_columns"]=sorted(observed)
                state["local_arms"][arm]["rival_written_columns"]=sorted(written)
                state["local_arms"][arm]["teacher_columns"]=sorted(supported)
                supported.update(written)
            mask=torch.ones(len(ids),dtype=torch.bool)
            mask[list(supported)]=False
            if not torch.equal(loop.w_projector[:,mask],W_before[:,mask]):
                raise RuntimeError("local rule touched unsupported projector columns")
            state["local_arms"][arm]["unsupported_columns_exact"]=int(mask.sum())
        state["local_arms"][arm]["final_memory_unchanged"]=memory_pin(core)==mem
        state["local_arms"][arm]["final_W_sha256"]=data_sha256(loop.w_projector)
        save()
    core.load_runtime_state(snapshot,remove_missing_attributes=True)
    if digest(core)!=anchor or data_sha256(snapshot)!=pin or memory_pin(core)!=mem:
        raise RuntimeError("final matched source anchor restore failed")
    loop=core.spiking_language_loop
    loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled=old_flags
    state["local_matched_anchor_restored"]=True;save()

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6091]);p.add_argument("--guarded",action="store_true");p.add_argument("--staged",action="store_true");p.add_argument("--orthogonal",action="store_true");p.add_argument("--retracted",action="store_true");p.add_argument("--competitive",action="store_true");p.add_argument("--waterfill",action="store_true")
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    if sum((a.guarded,a.staged,a.orthogonal,a.retracted,a.competitive,a.waterfill))>1:p.error("choose only one alternate protocol")
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json";from functools import partial
        run(seed,a.assets,path,b_hippocampus_only=True,local_protocol=partial(protocol,guarded_only=a.guarded,staged_only=a.staged,orthogonal_only=a.orthogonal,retraction_only=a.retracted,competition_only=a.competitive,waterfill_only=a.waterfill,archive_path=path.with_name(path.stem+"-A_post-features.npz")))
        d=json.loads(path.read_text());print(seed,d["status"],{k:{n:{x:v["completed_correct"] for x,v in s["result"].items()} for n,s in a["stages"].items()} for k,a in d.get("local_arms",{}).items()},flush=True)
if __name__=="__main__":main()
