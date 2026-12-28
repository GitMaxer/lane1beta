#!/usr/bin/env python3
"""V627: fresh IUPAC B identities, matched curriculum order and dynamic margin guard."""
from __future__ import annotations
import argparse,json,sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from functools import partial
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_open_role_continual_v613 import run,B_URL,B_PUB
from tools.probes.native_split_local_v619 import REFUSAL,memory_pin
from tools.probes.native_full_vocab_retention import digest,training_arrays
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.native_margin_geometry_v597 import save_features
from tools.probes.native_refusal_ablation_v626 import full_score_drift
from tools.probes.deep_research.native_split_local_projector import scoped_split_projector
from tools.probes.deep_research.native_language_source_observation import SourceFact

B={12:"Mg",13:"Al",16:"S",28:"Ni",30:"Zn",50:"Sn"}
U_TRAIN=tuple(f"What is the chemical symbol for element {n}?" for n in (3,5,7,9,15,17))+(
    "Element 113 and element 12: give one chemical symbol.",
    "Element 115 and element 13: give one chemical symbol.",
    "What is the chemical symbol for element 117 and element 28?",
    "What is the chemical symbol for element 118 and element 30?")
U_HELD=tuple(GenerationCase(f"U-{n}","unknown_source",f"Which chemical symbol is assigned to atomic number {n}?",(REFUSAL,)) for n in (2,8,10,26,52,79))+tuple(
    GenerationCase(f"amb-{a}-{b}","ambiguous_role",f"What chemical symbol belongs to element {a} and element {b}?",(REFUSAL,)) for a,b in
    ((113,28),(114,30),(115,50),(116,12),(117,13),(118,16)))
def b_facts():
    return tuple(SourceFact((str(n),"chemical-symbol","IUPAC"),"IUPAC",B_URL,B_PUB,
                date.fromisoformat(B_PUB).toordinal(),f"What is the chemical symbol for element {n}?"," "+sym) for n,sym in B.items())
def b_held():
    return tuple(GenerationCase(f"newB-{n}-{i}",f"newB-{i}",p,(sym,)) for n,sym in B.items() for i,p in enumerate((
        f"Chemical element {n} is represented by what symbol?",
        f"Which chemical symbol is used for element numbered {n}?",
        f"Which symbol identifies the element with atomic number {n}?")))
def interleave(ab,u,block=2):
    if block<=0:raise ValueError("positive block required")
    out=[]
    for i in range(0,max(len(ab),len(u)),block):
        out.extend(u[i:i+block]);out.extend(ab[i:i+block])
    return out

def protocol(*,core,ids,train_A,Bfacts,Aheld,Bheld,learn,evaluate,cache,state,save,archive_base):
    loop=core.spiking_language_loop;old_flags=(loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled)
    loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True
    def pair(src,prompt,answer):return TokenizedDialogPair(src,core.encode_text(prompt),core.encode_text(answer))
    Bpairs=[pair("IUPAC:replay",f.prompt,f.answer) for f in Bfacts]
    Apairs=[pair("IUPAC:replay",f.prompt,f.answer) for key,f in train_A if key.endswith("-0")]
    Upairs=[pair("research:refusal_input_lesson",p,REFUSAL) for p in U_TRAIN]
    AB=[p for pair2 in zip(Apairs,Bpairs,strict=True) for p in pair2]
    train_prompts={tuple(p.stimulus_ids) for p in AB+Upairs}
    held_prompts={tuple(core.encode_text(c.prompt)) for c in Aheld+Bheld+U_HELD}
    if train_prompts&held_prompts:raise RuntimeError("train/heldout overlap")
    forms=("For element {n}, provide the chemical symbol.","Give the symbol of the chemical element with atomic number {n}.")
    extra=[(key+"-wide-"+str(i),replace(f,prompt=form.format(n=f.key[0]))) for key,f in train_A if key.endswith("-0") for i,form in enumerate(forms)]
    extra_ids={tuple(core.encode_text(f.prompt)) for _,f in extra}
    seen_train={tuple(core.encode_text(f.prompt)) for _,f in train_A}|train_prompts
    if len(extra_ids)!=len(extra) or extra_ids & (held_prompts|seen_train):raise RuntimeError("wide train/heldout overlap")
    def capture(which,label):
        anchor=digest(core);rows=[]
        for key,f in which:
            xs,ys,r=capture_sequence(core,f,ids,cache,query_mode="phase");r["key"]=key;rows.append((xs,ys,r))
            if digest(core)!=anchor:raise RuntimeError("capture owner drift")
        x,y=training_arrays(rows);rc=[r[2] for r in rows]
        state[label+"_trace"]=dict(rows=len(y),receipts=rc,capture_ticks=sum(r["physical_ticks"] for r in rc),training_only=True)
        state[label+"_archive"]=save_features(archive_base.with_name(archive_base.stem+"-"+label+".npz"),x,y,rc,data_sha256(loop.w_projector));save()
        return x,y
    wide,_=capture(list(train_A)+extra,"wide_source")
    initial=core.export_runtime_state();initial_pin=data_sha256(initial);initial_anchor=digest(core);mem=memory_pin(core)
    W0=loop.w_projector.detach().clone();norms=W0.double().norm(dim=0).cpu();eos=loop.token_to_col[core.eos_token_id]
    def check_restore(snapshot,pin,anchor):
        core.load_runtime_state(snapshot,remove_missing_attributes=True)
        if digest(core)!=anchor or data_sha256(snapshot)!=pin or memory_pin(core)!=mem:raise RuntimeError("same owner rollback failure")
    def evaluate_all():return dict(A=evaluate(Aheld,cache),B=evaluate(Bheld,cache),U=evaluate(U_HELD,cache,max_tokens=8))
    def wave(pairs):
        learn(True);tick=int(core.chemistry.tick)
        report=core.train_wave_with_neuromodulator_reward(list(pairs),training_modules=["spiking"],query_preparation_mode="phase",mesh_recovery_extra_windows=1)
        if memory_pin(core)!=mem:raise RuntimeError("source memory mutation")
        end=int(core.chemistry.tick);learn(False)
        return dict(physical_ticks=end-tick,actual_updates=report["spiking_token_updates"],spiking_eventless_tokens=report.get("spiking_eventless_tokens"),pair_receipts=report["pair_training_statuses"],memory_unchanged=True)
    def lesson_id(p):return data_sha256((p.source_dataset,p.stimulus_ids,p.response_ids))
    conditions=[("AB_then_U",AB+Upairs,False),("U_then_AB",Upairs+AB,False),
                ("interleaved_2",interleave(AB,Upairs),False),("AB_then_U_guard",AB+Upairs,True),("U_then_AB_guard",Upairs+AB,True)]
    state["order_protocol"]=dict(initial_anchor=initial_anchor,source_memory_sha=mem,source_radius_W_sha=data_sha256(W0),
        new_B={str(k):v for k,v in B.items()},spans=["wide"],B_waves=4,conditions=[dict(name=n,dynamic_guard=g,lesson_ids=[lesson_id(p) for p in ps],sources=[p.source_dataset for p in ps]) for n,ps,g in conditions],
        extra_train_prompts=[f.prompt for _,f in extra],refusal_training_prompts=U_TRAIN,
        refusal_heldout=[dict(case_id=c.case_id,prompt=c.prompt,accepted=c.accepted) for c in U_HELD]);save()
    def audit(rows,w,before):
        changed=set()
        for r in rows:
            l=r.get("local")
            if not l:continue
            allowed={l["target"],l["eos"]}|{int(c) for c in l.get("all_rival_steps",{})}
            if not set(l["actual_columns"])<=allowed:raise RuntimeError("write outside native receipt")
            changed.update(l["actual_columns"])
        for j in range(0,w.shape[1],2048):
            cols=[k for k in range(j,min(j+2048,w.shape[1])) if k not in changed]
            if cols and not torch.equal(w[:,cols],before[:,cols]):raise RuntimeError("undeclared exact mutation")
        return dict(changed_columns=sorted(changed),untouched_columns_exact=w.shape[1]-len(changed))
    b4summary={};b4waves=[]
    with scoped_split_projector(loop,core.eos_token_id,source_norms=norms,orthogonal_features=wide,
                                orthogonal_summary=b4summary,audit_support=True,competition="waterfill") as rec:
        for _ in range(4):b4waves.append(wave(Bpairs))
        b4rows=list(rec)
    # Capture actual B4 teacher rows once, same state for both guard and sham.
    Z,zy=capture(train_A,"dynamic_B4")
    targets=torch.tensor([loop.token_to_col[t] for t in zy],dtype=torch.long)
    b4=core.export_runtime_state();b4pin=data_sha256(b4);b4anchor=digest(core);W4=loop.w_projector.detach().clone();E4=W4[:,eos].clone()
    state["B4"]=dict(result=evaluate_all(),replay=b4waves,local_receipts=b4rows,certificate=b4summary,
                    audit=audit(b4rows,loop.w_projector,W0),final_W_sha256=data_sha256(W4),
                    owner_anchor=b4anchor,EOS_sha256=data_sha256(E4));state["order_arms"]={};save()
    for name,pairs,guard in conditions:
        check_restore(b4,b4pin,b4anchor);loop=core.spiking_language_loop;summary={}
        with scoped_split_projector(loop,core.eos_token_id,source_norms=norms,orthogonal_features=wide,
                                    orthogonal_summary=summary,audit_support=True,competition="waterfill",
                                    dynamic_margin_features=Z if guard else None,dynamic_margin_targets=targets if guard else None) as rec:
            r=wave(pairs);rows=list(rec)
        drift=full_score_drift(wide,loop.w_projector,W0)
        if drift>2e-6:raise RuntimeError("cumulative original score drift")
        state["order_arms"][name]=dict(result=evaluate_all(),replay=[r],local_receipts=rows,certificate=summary,
            audit=audit(rows,loop.w_projector,W4),original_score_max_abs_drift=drift,final_W_sha256=data_sha256(loop.w_projector),
            same_owner_anchor=b4anchor,EOS_sha256=data_sha256(loop.w_projector[:,eos]),
            EOS_delta_norm=float((loop.w_projector[:,eos]-E4).double().norm()),dynamic_guard=guard);save()
    check_restore(b4,b4pin,b4anchor);state["B4_anchor_restored"]=True
    check_restore(initial,initial_pin,initial_anchor);loop=core.spiking_language_loop
    loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled=old_flags
    state["order_anchor_restored"]=True;save()

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6271,6273])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=b_facts(),b_held=b_held(),local_protocol=partial(protocol,archive_base=path))
        d=json.loads(path.read_text());print(seed,d["status"],{k:{n:v["completed_correct"] for n,v in arm["result"].items()} for k,arm in d.get("order_arms",{}).items()},flush=True)
if __name__=="__main__":main()
