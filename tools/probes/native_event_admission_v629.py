#!/usr/bin/env python3
"""V629 same-anchor event-admission and matched native B4 + U→AB curriculum."""
from __future__ import annotations
import argparse,json,sys
from dataclasses import asdict,replace
from datetime import date
from pathlib import Path
from functools import partial
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_open_role_continual_v613 import run,B_URL,B_PUB
from tools.probes.native_order_margin_v627 import B,b_facts,b_held,U_TRAIN,U_HELD
from tools.probes.native_split_local_v619 import REFUSAL,memory_pin
from tools.probes.native_full_vocab_retention import digest,training_arrays
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.native_margin_geometry_v597 import save_features
from tools.probes.native_refusal_ablation_v626 import full_score_drift
from tools.probes.deep_research.native_split_local_projector import scoped_split_projector
from tools.probes.deep_research.native_language_source_observation import SourceFact
from tools.probes.deep_research.native_event_recovery import weight_pins,idle_tick
from tools.probes.deep_research.native_event_admission import choose_idle_dose,scout_first_event

NEW_B={14:"Si",22:"Ti",24:"Cr",25:"Mn",27:"Co",34:"Se"}
def new_facts():
    return tuple(SourceFact((str(n),"chemical-symbol","IUPAC"),"IUPAC",B_URL,B_PUB,
        date.fromisoformat(B_PUB).toordinal(),f"What is the chemical symbol for element {n}?"," "+sym) for n,sym in NEW_B.items())
def new_held():
    return tuple(GenerationCase(f"newB-{n}-{i}",f"newB-{i}",p,(sym,)) for n,sym in NEW_B.items() for i,p in enumerate((
        f"Chemical element {n} is represented by what symbol?",
        f"Which chemical symbol is used for element numbered {n}?",
        f"Which symbol identifies the element with atomic number {n}?")))
def refusal_inventory(fresh):
    if not fresh:return U_TRAIN,U_HELD
    train=tuple(f"What is the chemical symbol for element {n}?" for n in (3,5,7,9,15,17))+(
       "Element 113 and element 14: give one chemical symbol.",
       "Element 115 and element 22: give one chemical symbol.",
       "What is the chemical symbol for element 117 and element 25?",
       "What is the chemical symbol for element 118 and element 27?")
    held=tuple(c for c in U_HELD if c.case_id.startswith("U-"))+tuple(
       GenerationCase(f"amb-{a}-{b}","ambiguous_role",f"What chemical symbol belongs to element {a} and element {b}?",(REFUSAL,))
       for a,b in zip(range(113,119),NEW_B,strict=True))
    return train,held

def protocol(*,core,ids,train_A,Bfacts,Aheld,Bheld,learn,evaluate,cache,state,save,archive_base,fresh):
    learn(False)
    loop=core.spiking_language_loop
    old_flags=(loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled)
    loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True
    snapshot=core.export_runtime_state();pin=data_sha256(snapshot);anchor=digest(core);mem=memory_pin(core);weights=weight_pins(core)
    W0=loop.w_projector.detach().clone();norms=W0.double().norm(dim=0).cpu()
    canonical=tuple((k,f) for k,f in train_A if k.endswith("-0"))
    prompts=tuple(f.prompt for _,f in canonical)
    forms=("For element {n}, provide the chemical symbol.","Give the symbol of the chemical element with atomic number {n}.")
    extra=[(key+"-wide-"+str(i),replace(f,prompt=form.format(n=f.key[0]))) for key,f in canonical for i,form in enumerate(forms)]
    u_train,u_held=refusal_inventory(fresh)
    held={tuple(core.encode_text(c.prompt)) for c in Aheld+Bheld+u_held}
    all_train={tuple(core.encode_text(p)) for p in [f.prompt for _,f in list(train_A)+extra]+[f.prompt for f in Bfacts]+list(u_train)}
    if held&all_train:raise RuntimeError("training/heldout overlap")
    def pair(src,prompt,answer):return TokenizedDialogPair(src,core.encode_text(prompt),core.encode_text(answer))
    Bpairs=[pair("IUPAC:replay",f.prompt,f.answer) for f in Bfacts]
    Apairs=[pair("IUPAC:replay",f.prompt,f.answer) for _,f in canonical]
    Upairs=[pair("research:refusal_input_lesson",p,REFUSAL) for p in u_train]
    mixed=Upairs+[p for ab in zip(Apairs,Bpairs,strict=True) for p in ab]
    def restore():
        core.load_runtime_state(snapshot,remove_missing_attributes=True)
        if digest(core)!=anchor or data_sha256(snapshot)!=pin or memory_pin(core)!=mem or weight_pins(core)!=weights:
            raise RuntimeError("exact post-storage rollback failed")
    def recover(dose):
        receipts=[idle_tick(core) for _ in range(dose)]
        if weight_pins(core)!=weights or memory_pin(core)!=mem:raise RuntimeError("idle mutated learned weight/source")
        return receipts
    candidates={}
    def probe(dose,prompts):
        restore()
        idle=recover(dose)
        rows=[scout_first_event(core,p,cache) for p in prompts]
        candidates[str(dose)]=dict(idle_receipts=idle,scouts=[asdict(r) for r in rows],eventful=sum(r.eventful for r in rows),
            physical_ticks=dose+sum(r.physical_ticks for r in rows),owner_after_idle=digest(core))
        restore()
        return rows
    selected,attempts=choose_idle_dose(prompts,probe)
    state["admission"]=dict(anchor=anchor,source_pin=mem,weight_pins=weights,prompts=prompts,doses=[0,3,6,12],
       selected_dose=selected,candidates=candidates,search_physical_ticks=sum(v["physical_ticks"] for v in candidates.values()),
       target_used=False,heldout_used=False,actual_training_visits=[len(Bpairs)]*4+[len(mixed)],
       B_facts={f.key[0]:f.answer for f in Bfacts},fresh_source_inventory=fresh)
    state["admission_arms"]={};save()
    def capture(which,dose,label):
        own=digest(core);rows=[]
        for key,f in which:
            xs,ys,r=capture_sequence(core,f,ids,cache,query_mode="phase");r["key"]=key;rows.append((xs,ys,r))
            if digest(core)!=own:raise RuntimeError("physical capture drift")
        rc=[r[2] for r in rows];positions=[p for r in rc for p in r["positions"]]
        summary=dict(rows=sum(len(r[1]) for r in rows),expected=len(positions),
          eventful_content=sum(p["eventful"] and p["target"]!=core.eos_token_id for p in positions),
          eventful_stop=sum(p["eventful"] and p["target"]==core.eos_token_id for p in positions),
          capture_ticks=sum(r["physical_ticks"] for r in rc),receipts=rc,training_only=True)
        if not summary["rows"]:return None,(),summary
        x,y=training_arrays(rows)
        summary["archive"]=save_features(archive_base.with_name(f"{archive_base.stem}-dose{dose}-{label}.npz"),x,y,rc,data_sha256(loop.w_projector))
        return x,y,summary
    def wave(pairs):
        learn(True);tick=int(core.chemistry.tick)
        report=core.train_wave_with_neuromodulator_reward(list(pairs),training_modules=["spiking"],query_preparation_mode="phase",mesh_recovery_extra_windows=1)
        end=int(core.chemistry.tick);learn(False)
        if memory_pin(core)!=mem:raise RuntimeError("source memory mutation")
        return dict(physical_ticks=end-tick,actual_updates=report["spiking_token_updates"],spiking_eventless_tokens=report.get("spiking_eventless_tokens"),pair_receipts=report["pair_training_statuses"],memory_unchanged=True)
    def evaluate_all():return dict(A=evaluate(Aheld,cache),B=evaluate(Bheld,cache),U=evaluate(u_held,cache,max_tokens=8))
    def audit(rows,before):
        changed=set()
        for rec in rows:
            loc=rec.get("local")
            if loc:
                allowed={loc["target"],loc["eos"]}|{int(c) for c in loc.get("all_rival_steps",{})}
                if not set(loc["actual_columns"])<=allowed:raise RuntimeError("write outside receipt")
                changed.update(loc["actual_columns"])
        w=loop.w_projector
        for j in range(0,w.shape[1],2048):
            cols=[k for k in range(j,min(j+2048,w.shape[1])) if k not in changed]
            if cols and not torch.equal(w[:,cols],before[:,cols]):raise RuntimeError("undeclared exact mutation")
        return dict(changed_columns=sorted(changed),untouched_columns_exact=w.shape[1]-len(changed))
    # Duplicate choices are exact same treatment from same owner; no duplicate fit.
    dose_arms={0:["stock"],3:["fixed_idle3"]}
    if selected is not None:dose_arms.setdefault(selected,[]).append("adaptive")
    else:state["admission_arms"]["adaptive"]=dict(status="abstained_no_first_event_coverage");save()
    for dose,names in dose_arms.items():
        restore();idle=recover(dose);row=dict(status="in_progress",dose=dose,idle_receipts=idle,equivalent_arms=names,
            owner=digest(core),source_unchanged=memory_pin(core)==mem,weights_unchanged=weight_pins(core)==weights)
        # Choice is frozen before labels are captured or any heldout scoring.
        row["before_training"]=evaluate_all()
        wide,_,row["wide_trace"]=capture(list(train_A)+extra,dose,"wide")
        row["canonical_eventful"]=sum(p["eventful"] for r in row["wide_trace"]["receipts"] if r["key"].endswith("-0") and "-wide-" not in r["key"] for p in r["positions"])
        if wide is None:
            row["status"]="held_no_physical_training_rows"
        else:
            bsum={};waves=[]
            with scoped_split_projector(loop,core.eos_token_id,source_norms=norms,orthogonal_features=wide,
                   orthogonal_summary=bsum,audit_support=True,competition="waterfill") as rec:
                for _ in range(4):waves.append(wave(Bpairs))
                b_rows=list(rec)
            row["B4"]=dict(result=evaluate_all(),replay=waves,local_receipts=b_rows,certificate=bsum,
                 audit=audit(b_rows,W0),final_W_sha256=data_sha256(loop.w_projector))
            Z,zy,row["dynamic_trace"]=capture(train_A,dose,"B4")
            W4=loop.w_projector.detach().clone();summary={}
            if Z is None:
                row["status"]="held_no_dynamic_rows"
            else:
                targets=torch.tensor([loop.token_to_col[t] for t in zy],dtype=torch.long)
                with scoped_split_projector(loop,core.eos_token_id,source_norms=norms,orthogonal_features=wide,
                    orthogonal_summary=summary,audit_support=True,competition="waterfill",
                    dynamic_margin_features=Z,dynamic_margin_targets=targets) as rec:
                    r=wave(mixed);rr=list(rec)
                drift=full_score_drift(wide,loop.w_projector,W0)
                if drift>2e-6:raise RuntimeError("cumulative original score drift")
                row["mixed"]=dict(result=evaluate_all(),replay=[r],local_receipts=rr,certificate=summary,
                    audit=audit(rr,W4),original_score_max_abs_drift=drift,final_W_sha256=data_sha256(loop.w_projector))
                row["status"]="complete"
            del W4
        restore();row["anchor_restored"]=True
        for name in names:state["admission_arms"][name]=row if name==names[0] else dict(status=row["status"],exact_treatment_alias=names[0],dose=dose)
        save()
    restore();loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled=old_flags
    state["admission_anchor_restored"]=True;save()

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6273,6291,6293])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        fresh=seed!=6273;path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=new_facts() if fresh else b_facts(),b_held=new_held() if fresh else b_held(),local_protocol=partial(protocol,archive_base=path,fresh=fresh))
        d=json.loads(path.read_text());print(seed,d["status"],d.get("admission",{}).get("selected_dose"),{k:(v["status"],v.get("dose"),v.get("exact_treatment_alias")) for k,v in d.get("admission_arms",{}).items()},flush=True)
if __name__=="__main__":main()
