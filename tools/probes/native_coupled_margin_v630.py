#!/usr/bin/env python3
"""V630 isolate exact-score vs coupled margin feasible learning at same recovered owner."""
from __future__ import annotations
import argparse,json,sys
from dataclasses import asdict,replace
from pathlib import Path
from functools import partial
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_open_role_continual_v613 import run
from tools.probes.native_order_margin_v627 import b_facts,b_held
from tools.probes.native_event_admission_v629 import new_facts,new_held,refusal_inventory
from tools.probes.native_split_local_v619 import REFUSAL,memory_pin
from tools.probes.native_full_vocab_retention import digest,training_arrays
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.native_margin_geometry_v597 import save_features
from tools.probes.native_refusal_ablation_v626 import full_score_drift
from tools.probes.deep_research.native_split_local_projector import scoped_split_projector
from tools.probes.deep_research.native_coupled_margin_guard import CoupledMarginGuard
from tools.probes.deep_research.native_coupled_margin_projector import scoped_coupled_projector
from tools.probes.deep_research.native_event_recovery import weight_pins,idle_tick
from tools.probes.deep_research.native_event_admission import choose_idle_dose,scout_first_event

def protocol(*,core,ids,train_A,Bfacts,Aheld,Bheld,learn,evaluate,cache,state,save,archive_base,fresh,blends,slab=False,role_switch=None,crossover_only=False,refusal_sets=None,crossover_variant="guarded",retain_b4=False,retention_order_test=False,preview_mode="full",retention_evidence_test=False,retention_scope_test=False,transaction_mode="full",replication_test=False,coordination_canary_test=False,canary_cases=(),owner_crossover_test=False,owner_crossover_arm="stock",retention_dynamic_test=False,retention_admission_test=False,retention_prefix_test=False,polarity_canary_test=False,polarity_cases=()):
    if polarity_canary_test and (not coordination_canary_test or not polarity_cases):raise ValueError("polarity canary requires coordinated baseline and new counterbalanced cases")
    if retention_prefix_test and (not retention_dynamic_test or retention_admission_test):raise ValueError("isolated actual prefix trace requires dynamic source fork")
    if retention_admission_test and not retention_dynamic_test:raise ValueError("state-transition admission requires dynamic source fork")
    if retention_dynamic_test and (not retain_b4 or retention_scope_test or retention_order_test or retention_evidence_test or replication_test):raise ValueError("isolated split-state source guard required")
    if owner_crossover_test and (not retention_scope_test or replication_test or coordination_canary_test or owner_crossover_arm not in ("stock","canonical","scope")):raise ValueError("isolated owner crossover arm required")
    if coordination_canary_test and (not retention_scope_test or replication_test or not canary_cases):raise ValueError("coordination canary needs isolated scope arm and explicit cases")
    if replication_test and not retention_scope_test:raise ValueError("replication requires scope fork")
    if retention_scope_test and (not retain_b4 or retention_order_test or retention_evidence_test):raise ValueError("scope retention requires isolated B4 fork")
    if retention_evidence_test and (not retain_b4 or retention_order_test):raise ValueError("evidence test requires a separate B4 retention fork")
    if retention_order_test and not retain_b4:raise ValueError("ordering requires B4 retention")
    if retain_b4 and (not crossover_only or not slab or crossover_variant!="scoped" or role_switch is None):
        raise ValueError("B4 retention experiment requires isolated slab scope crossover")
    learn(False)
    loop=core.spiking_language_loop
    old_flags=(loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled)
    loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True
    storage_snapshot=core.export_runtime_state();pin=data_sha256(storage_snapshot);anchor=digest(core);mem=memory_pin(core);weights=weight_pins(core)
    W0=loop.w_projector.detach().clone();norms=W0.double().norm(dim=0).cpu()
    canonical=tuple((k,f) for k,f in train_A if k.endswith("-0"))
    prompts=tuple(f.prompt for _,f in canonical)
    forms=("For element {n}, provide the chemical symbol.","Give the symbol of the chemical element with atomic number {n}.")
    extra=[(key+"-wide-"+str(i),replace(f,prompt=form.format(n=f.key[0]))) for key,f in canonical for i,form in enumerate(forms)]
    u_train,u_held=refusal_inventory(fresh) if refusal_sets is None else refusal_sets
    held={tuple(core.encode_text(c.prompt)) for c in Aheld+Bheld+u_held+tuple(canary_cases)+tuple(polarity_cases)}
    scope_B=[]
    if retention_scope_test:
        for i,(f,(_,a)) in enumerate(zip(Bfacts,canonical,strict=True)):
            n=f.key[0];m=a.key[0]
            scope_B.extend(((n+"-source-alt",replace(f,prompt=f"Element {n}: state its chemical symbol.")),
                            (n+"-source-scope",replace(f,prompt=f"Please give the symbol for element {n}; mention the mass of element {m}."))))
    all_train={tuple(core.encode_text(p)) for p in [f.prompt for _,f in list(train_A)+extra+scope_B]+[f.prompt for f in Bfacts]+list(u_train)}
    if held&all_train:raise RuntimeError("training/heldout overlap")
    if crossover_variant=="scoped":
        from collections import Counter
        groups={}
        for c in Bheld:
            if c.case_id.startswith(("scopeA-","scopeB-")):
                groups.setdefault(c.case_id.rsplit("-",1)[0],[]).append(list(core.encode_text(c.prompt)))
        if not groups or any(len(v)!=2 for v in groups.values()):raise RuntimeError("unpaired scope contrast inventory")
        state["scope_bag_audit"]={k:dict(equal=Counter(v[0])==Counter(v[1]),token_ids=v) for k,v in groups.items()}
    if canary_cases:state["canary_input_audit"]={c.case_id:list(core.encode_text(c.prompt)) for c in canary_cases+tuple(polarity_cases)}
    def pair(src,prompt,answer):return TokenizedDialogPair(src,core.encode_text(prompt),core.encode_text(answer))
    Bpairs=[pair("IUPAC:replay",f.prompt,f.answer) for f in Bfacts]
    Apairs=[pair("IUPAC:replay",f.prompt,f.answer) for _,f in canonical]
    Upairs=[pair("research:refusal_input_lesson",p,REFUSAL) for p in u_train]
    ab_mixed=[p for ab in zip(Apairs,Bpairs,strict=True) for p in ab]
    mixed=Upairs+ab_mixed
    def restore_storage():
        core.load_runtime_state(storage_snapshot,remove_missing_attributes=True)
        if digest(core)!=anchor or data_sha256(storage_snapshot)!=pin or memory_pin(core)!=mem or weight_pins(core)!=weights:
            raise RuntimeError("post-storage exact rollback failed")
    def recover(dose):
        receipts=[idle_tick(core) for _ in range(dose)]
        if weight_pins(core)!=weights or memory_pin(core)!=mem:raise RuntimeError("idle mutated learned weight/source")
        return receipts
    candidates={}
    def probe(dose,prompts):
        restore_storage();idle=recover(dose)
        rows=[scout_first_event(core,p,cache) for p in prompts]
        candidates[str(dose)]=dict(idle_receipts=idle,scouts=[asdict(r) for r in rows],eventful=sum(r.eventful for r in rows),
            physical_ticks=dose+sum(r.physical_ticks for r in rows),owner_after_idle=digest(core))
        restore_storage()
        return rows
    selected,_=choose_idle_dose(prompts,probe)
    state["coupled_protocol"]=dict(anchor=anchor,source_pin=mem,weight_pins=weights,prompts=prompts,
        selected_dose=selected,candidates=candidates,search_physical_ticks=sum(v["physical_ticks"] for v in candidates.values()),
        target_used_for_choice=False,heldout_used_for_choice=False,actual_training_visits=[len(Bpairs)]*4+[len(mixed)],
        fresh_source_inventory=fresh,blends=blends,source_radius_cap=1.25,reference="exact_wide_score",preview_mode=preview_mode,transaction_mode=transaction_mode)
    state["coupled_arms"]={};save()
    if selected is None:
        state["coupled_protocol"]["status"]="held_no_event_admission";restore_storage()
        loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled=old_flags
        state["coupled_anchor_restored"]=True;save();return
    restore_storage();idle=recover(selected)
    recovered=core.export_runtime_state();rpin=data_sha256(recovered);ranchor=digest(core)
    if ranchor!=candidates[str(selected)]["owner_after_idle"]:raise RuntimeError("scout/replay owner mismatch")
    state["coupled_protocol"].update(recovered_anchor=ranchor,idle_receipts=idle)
    def restore():
        core.load_runtime_state(recovered,remove_missing_attributes=True)
        if digest(core)!=ranchor or data_sha256(recovered)!=rpin or weight_pins(core)!=weights or memory_pin(core)!=mem:
            raise RuntimeError("recovered same-owner rollback failed")
    def capture(which,label):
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
        summary["archive"]=save_features(archive_base.with_name(f"{archive_base.stem}-{label}.npz"),x,y,rc,data_sha256(loop.w_projector))
        return x,torch.tensor([loop.token_to_col[t] for t in y],dtype=torch.long),summary
    def wave(pairs):
        learn(True);tick=int(core.chemistry.tick)
        report=core.train_wave_with_neuromodulator_reward(list(pairs),training_modules=["spiking"],query_preparation_mode="phase",mesh_recovery_extra_windows=1)
        end=int(core.chemistry.tick);learn(False)
        if memory_pin(core)!=mem:raise RuntimeError("source memory mutation")
        return dict(physical_ticks=end-tick,actual_updates=report["spiking_token_updates"],spiking_eventless_tokens=report.get("spiking_eventless_tokens"),pair_receipts=report["pair_training_statuses"],memory_unchanged=True)
    def evaluate_all(include_canary=False):
        result=dict(A=evaluate(Aheld,cache),B=evaluate(Bheld,cache),U=evaluate(u_held,cache,max_tokens=8))
        if include_canary and canary_cases:result["C"]=evaluate(tuple(canary_cases),cache,max_tokens=8)
        if include_canary and polarity_cases:result["P"]=evaluate(tuple(polarity_cases),cache,max_tokens=8)
        return result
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
    wide,yt,state["wide_trace"]=capture(list(train_A)+extra,"wide")
    state["before_training"]=evaluate_all();save()
    if wide is None:
        state["coupled_protocol"]["status"]="held_no_teacher_rows";restore_storage()
        loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled=old_flags
        state["coupled_anchor_restored"]=True;save();return
    floor=CoupledMarginGuard(W0,wide,yt,loop.token_to_col[core.eos_token_id])
    state["coupled_protocol"]["old_margin_floor_sha"]=data_sha256((floor.content_floor,floor.role_floor))
    def floor_audit():
        c,r=floor._shortfalls(floor._table(loop.w_projector))
        if max(c,r)>floor.tol:raise RuntimeError("initial full old margin floor not retained")
        return dict(content_shortfall=c,role_shortfall=r)
    conditions=[("exact",None)]+[(f"coupled_{blend:g}",blend) for blend in blends]
    if slab:conditions.append(("slab_1",1.))
    if crossover_only:
        if role_switch is None or not slab:raise ValueError("role crossover requires slab and input-only variant")
        conditions=[("slab_1",1.)]
    def role_crossover(baseline,variant=None):
        if role_switch is None:return None
        owner=digest(core);p=weight_pins(core);m=memory_pin(core)
        variant=crossover_variant if variant is None else variant
        role_switch(variant)
        try:guarded=evaluate_all()
        finally:role_switch("original")
        if digest(core)!=owner or weight_pins(core)!=p or memory_pin(core)!=m:
            raise RuntimeError("fixed-W role crossover altered owner")
        # Repeat baseline under restored map, including all raw rollout rows.
        repeat=evaluate_all()
        if any(baseline[k]["rows"]!=repeat[k]["rows"] for k in baseline):
            raise RuntimeError("role crossover restore raw parity failure")
        if digest(core)!=owner or weight_pins(core)!=p or memory_pin(core)!=m:raise RuntimeError("repeat owner changed")
        return dict(guarded=guarded,original_repeat=repeat,owner=owner,weights=p,source= m,exact_owner_restored=True,
                    original_raw_parity=True,variant=variant)
    for name,blend in conditions:
        restore();row=dict(status="in_progress",blend=blend,recovered_anchor=ranchor,wide_feature_sha=data_sha256(wide))
        state["coupled_arms"][name]=row;save()
        def scope(summary,Z=None,zy=None):
            if blend is None:
                return scoped_split_projector(loop,core.eos_token_id,source_norms=norms,orthogonal_features=wide,
                    orthogonal_summary=summary,audit_support=True,competition="waterfill",
                    dynamic_margin_features=Z,dynamic_margin_targets=zy)
            x=wide if Z is None else torch.cat([wide,Z],dim=0)
            y=yt if zy is None else torch.cat([yt,zy],dim=0)
            return scoped_coupled_projector(loop,core.eos_token_id,features=x,targets=y,reference_features=wide,
                source_norms=norms,summary=summary,blend=blend,direction_policy="slab" if name=="slab_1" else "raw",preview_mode=preview_mode,transaction_mode=transaction_mode)
        bsum={};waves=[]
        with scope(bsum) as rec:
            for _ in range(4):waves.append(wave(Bpairs))
            b_rows=list(rec)
        row["B4"]=dict(result=evaluate_all(),replay=waves,local_receipts=b_rows,certificate=bsum,
                 audit=audit(b_rows,W0),original_floor=floor_audit(),original_score_drift=full_score_drift(wide,loop.w_projector,W0),
                 final_W_sha256=data_sha256(loop.w_projector));save()
        if role_switch is not None:row["B4"]["role_crossover"]=role_crossover(row["B4"]["result"]);save()
        Z,zy,row["dynamic_trace"]=capture(train_A,f"{name}-B4")
        W4=loop.w_projector.detach().clone();summary={}
        if retain_b4:
            ZB,zyB,row["B4_source_trace"]=capture([(f.key[0]+"-source",f) for f in Bfacts],f"{name}-B4-B")
            if retention_scope_test:
                c0=role_switch("scoped")
                try:ZS,zsY,row["B4_scope_source_trace"]=capture(scope_B,f"{name}-B4-Bscope")
                finally:c1=role_switch("original")
                row["B4_scope_source_trace"]["role_counts"]={k:c1[k]-c0.get(k,0) for k in c1 if c1[k]!=c0.get(k,0)}
            b4snapshot=core.export_runtime_state();b4pin=data_sha256(b4snapshot)
            b4anchor=digest(core);b4weights=weight_pins(core);b4mem=memory_pin(core)
            row["B4_retention_protocol"]=dict(anchor=b4anchor,snapshot_sha=b4pin,weights=b4weights,source=b4mem,
                source_prompt_inventory=[f.prompt for f in Bfacts],source_only=True,
                learned_target_selection=False,heldout_used_for_choice=False,
                B4_W_sha=data_sha256(W4),original_reference_rank_basis="wide",mixed_visits=len(mixed))
            if ZB is None or Z is None:
                row["status"]="held_no_dynamic_rows";restore();row["anchor_restored"]=True;save();continue
            floorB=CoupledMarginGuard(W4,ZB,zyB,loop.token_to_col[core.eos_token_id])
            row["B4_retention_protocol"]["source_floor_sha"]=data_sha256((floorB.content_floor,floorB.role_floor))
            row["B4_retention_protocol"]["source_rows"]=len(ZB)
            row["B4_retention_protocol"]["source_positive_role_rows"]=int((floorB.role_floor>0).sum())
            row["B4_retention_protocol"]["source_positive_content_rows"]=int(((floorB.content_floor>0)&floorB.cont).sum())
            if retention_scope_test:
                if ZS is None:
                    row["status"]="held_no_scope_rows";restore();row["anchor_restored"]=True;save();continue
                floorS=CoupledMarginGuard(W4,ZS,zsY,loop.token_to_col[core.eos_token_id])
                row["B4_retention_protocol"]["scope_source_prompt_inventory"]=[f.prompt for _,f in scope_B]
                row["B4_retention_protocol"]["scope_source_floor_sha"]=data_sha256((floorS.content_floor,floorS.role_floor))
                row["B4_retention_protocol"]["scope_source_rows"]=len(ZS)
                row["B4_retention_protocol"]["scope_positive_content_rows"]=int(((floorS.content_floor>0)&floorS.cont).sum())
                row["B4_retention_protocol"]["scope_positive_role_rows"]=int((floorS.role_floor>0).sum())
                def scope_B_floor_audit(require=False):
                    c,r=floorS._shortfalls(floorS._table(loop.w_projector))
                    if require and max(c,r)>floorS.tol:raise RuntimeError("role-conditioned B source floor lost")
                    return dict(content_shortfall=c,role_shortfall=r)
            def restore_B4():
                core.load_runtime_state(b4snapshot,remove_missing_attributes=True)
                if (digest(core)!=b4anchor or data_sha256(b4snapshot)!=b4pin or
                    weight_pins(core)!=b4weights or memory_pin(core)!=b4mem or not torch.equal(loop.w_projector,W4)):
                    raise RuntimeError("exact B4 owner restore failed")
            def source_B_floor_audit(require=False):
                c,r=floorB._shortfalls(floorB._table(loop.w_projector))
                if require and max(c,r)>floorB.tol:raise RuntimeError("B4 source floor lost")
                return dict(content_shortfall=c,role_shortfall=r)
            save()
        if Z is None:
            row["status"]="held_no_dynamic_rows"
        elif retention_dynamic_test:
            restore_B4();ss={}
            oldZ=torch.cat([Z,ZB]);oldY=torch.cat([zy,zyB])
            with scope(ss,oldZ,oldY) as rec:r=wave(ab_mixed);rr=list(rec)
            row["split_AB"]=dict(result=evaluate_all(),replay=[r],local_receipts=rr,certificate=ss,
                audit=audit(rr,W4),original_floor=floor_audit(),original_score_drift=full_score_drift(wide,loop.w_projector,W0),
                final_W_sha256=data_sha256(loop.w_projector),B4_source_floor=source_B_floor_audit(require=True))
            row["split_AB"]["role_crossover"]=role_crossover(row["split_AB"]["result"]);save()
            # Same source prompt inventory already seen by the old guard,
            # now read under the actual shared post-AB physiological owner.
            current_which=[("A-current-"+k,f) for k,f in list(train_A)+extra]+[("B-current-"+f.key[0],f) for f in Bfacts]
            XC,YC,row["post_AB_current_trace"]=capture(current_which,f"{name}-postAB-current")
            if XC is None:
                row["status"]="held_no_current_rows";restore_B4();restore();row["anchor_restored"]=True;save();continue
            Wab=loop.w_projector.detach().clone()
            current_floor=CoupledMarginGuard(Wab,XC,YC,loop.token_to_col[core.eos_token_id])
            postAB=core.export_runtime_state();abpin=data_sha256(postAB);abanchor=digest(core);abweights=weight_pins(core);abmem=memory_pin(core)
            row["dynamic_post_AB_protocol"]=dict(anchor=abanchor,snapshot_sha=abpin,weights=abweights,source=abmem,
                W_sha=data_sha256(Wab),source_prompts=[f.prompt for _,f in current_which],source_only=True,
                actual_rows=len(XC),positive_content_rows=int(((current_floor.content_floor>0)&current_floor.cont).sum()),
                positive_role_rows=int((current_floor.role_floor>0).sum()),
                floor_sha=data_sha256((current_floor.content_floor,current_floor.role_floor)),
                heldout_used_for_choice=False,shared_AB_visits=len(ab_mixed),matched_U_visits=len(Upairs),
                reference="old_wide",same_source_inventory_new_physiological_state=True)
            def restore_AB():
                core.load_runtime_state(postAB,remove_missing_attributes=True)
                if (digest(core)!=abanchor or data_sha256(postAB)!=abpin or weight_pins(core)!=abweights or
                    memory_pin(core)!=abmem or not torch.equal(loop.w_projector,Wab)):
                    raise RuntimeError("shared actual AB owner restore failed")
            def current_audit(require=False):
                c,r=current_floor._shortfalls(current_floor._table(loop.w_projector))
                if require and max(c,r)>current_floor.tol:raise RuntimeError("current physical source floor lost")
                return dict(content_shortfall=c,role_shortfall=r)
            save()
            if retention_admission_test:
                from tools.probes.deep_research.native_source_state_admission import eventful_keys,full_source_gaps,source_state_admission
                restore_AB()
                row["state_admission_protocol"]=dict(policy="full_then_first_half_then_second_half_only_if_prior_admitted",
                    gate="preserve_all_previously_positive_paired_source_positions",heldout_used_for_choice=False,
                    source_prompt_inventory=[f.prompt for _,f in current_which],
                    full_visits=len(Upairs),half_visits=len(Upairs)//2,maximum_attempted_visits=len(Upairs)*2)
                row["state_admission_candidates"]={}
                def attempt(label,lessons,Xpre,Ypre,pretrace):
                    start_snapshot=core.export_runtime_state();sp=data_sha256(start_snapshot);sa=digest(core)
                    sw=weight_pins(core);sm=memory_pin(core);Wbefore=loop.w_projector.detach().clone()
                    def restore_attempt():
                        core.load_runtime_state(start_snapshot,remove_missing_attributes=True)
                        if (digest(core)!=sa or data_sha256(start_snapshot)!=sp or weight_pins(core)!=sw or
                            memory_pin(core)!=sm or not torch.equal(loop.w_projector,Wbefore)):
                            raise RuntimeError("rejected physical state transition rollback failed")
                    prekeys=eventful_keys(pretrace["receipts"])
                    pc,pr=full_source_gaps(Wbefore,Xpre,Ypre,loop.token_to_col[core.eos_token_id])
                    summary={}
                    with scope(summary,torch.cat([oldZ,Xpre]),torch.cat([oldY,Ypre])) as rec:
                        r=wave(lessons);rr=list(rec)
                    row["state_admission_candidates"][label]=v=dict(result={},replay=[r],local_receipts=rr,certificate=summary,
                        audit=audit(rr,Wbefore),original_floor=floor_audit(),original_score_drift=full_score_drift(wide,loop.w_projector,W0),
                        final_W_sha256=data_sha256(loop.w_projector),B4_source_floor=source_B_floor_audit(require=True),
                        pre_owner=sa,pre_snapshot_sha=sp,pre_weights=sw,pre_source=sm,pre_W_sha=data_sha256(Wbefore),
                        pre_trace_sha=pretrace["archive"]["sha256"],pre_keys=prekeys,pre_content=pc.tolist(),pre_role=pr.tolist())
                    Xpost,Ypost,posttrace=capture(current_which,f"{name}-state-admit-{label}")
                    postkeys=eventful_keys(posttrace["receipts"])
                    if Xpost is None:
                        cc=torch.empty(0,dtype=torch.float64);cr=cc
                    else:cc,cr=full_source_gaps(loop.w_projector,Xpost,Ypost,loop.token_to_col[core.eos_token_id])
                    decision=source_state_admission(prekeys,pc,pr,postkeys,cc,cr,eos_token=core.eos_token_id)
                    v.update(post_trace=posttrace,post_keys=postkeys,post_content=cc.tolist(),post_role=cr.tolist(),
                        gate=decision,post_owner=digest(core),post_weights=weight_pins(core),post_source=memory_pin(core))
                    if not decision["admitted"]:
                        restore_attempt();v["rejected_exact_owner_restored"]=True
                    else:v["admitted_owner_retained"]=True
                    save()
                    return decision["admitted"],Xpost,Ypost,posttrace
                decisions=[]
                ok,Xnext,Ynext,nexttrace=attempt("full",Upairs,XC,YC,row["post_AB_current_trace"])
                if ok:decisions.append("full")
                else:
                    n=len(Upairs)//2
                    ok,Xnext,Ynext,nexttrace=attempt("first_half",Upairs[:n],XC,YC,row["post_AB_current_trace"])
                    if ok:
                        decisions.append("first_half")
                        ok,_,_,_=attempt("second_half",Upairs[n:],Xnext,Ynext,nexttrace)
                        if ok:decisions.append("second_half")
                selected=evaluate_all()
                row["state_admission_final"]=dict(admitted_candidates=decisions,result=selected,
                    role_crossover=role_crossover(selected),W_sha=data_sha256(loop.w_projector),owner=digest(core),
                    source=memory_pin(core),original_floor=floor_audit(),B4_source_floor=source_B_floor_audit(require=True))
                restore_AB();row["state_admission_final"]["AB_anchor_restored"]=True
                restore_B4();row["B4_anchor_restored"]=True;row["status"]="complete";restore();row["anchor_restored"]=True;save();continue
            if retention_prefix_test:
                import tempfile
                from ziwago.evaluation.native_generation_probe import GenerationCase
                from tools.probes.deep_research.native_pair_boundary_capture import observe_pair_boundaries,load_boundary
                from tools.probes.deep_research.native_source_state_admission import eventful_keys
                restore_AB();ss={}
                # Fixed source-only probe inventory selected from V657 full
                # candidate's actual lost source rows, never heldout answers.
                # Retain all six canonical A controls and the affected
                # two additional A surfaces + two B canonical source facts.
                affected_A={"118-1","118-0-wide-1"}
                affected_B={"28","38"}
                extra_probes=[(k,f) for k,f in list(train_A)+extra if k in affected_A]
                b_probes=[("B-"+f.key[0],f) for f in Bfacts if f.key[0] in affected_B]
                if len(extra_probes)!=2 or len(b_probes)!=2:raise ValueError("fixed V657 source-only affected probe inventory missing")
                probe_which=list(canonical)+extra_probes+b_probes
                canon_keys={k for k,_ in canonical}
                source_cases=tuple(GenerationCase("source-"+k,"source_A_canonical" if k in canon_keys else "source_affected_B" if k.startswith("B-") else "source_affected_A",f.prompt,(f.answer.strip(),)) for k,f in probe_which)
                prefix_rows=[]
                with tempfile.TemporaryDirectory(prefix="v658-prefix-snapshots-") as tmp:
                    with scope(ss,torch.cat([oldZ,XC]),torch.cat([oldY,YC])) as rec:
                        with observe_pair_boundaries(core,Upairs,tmp) as boundaries:r=wave(Upairs)
                        rr=list(rec)
                    row["U_dynamic"]=dict(result=evaluate_all(),replay=[r],local_receipts=rr,certificate=ss,
                        audit=audit(rr,Wab),original_floor=floor_audit(),original_score_drift=full_score_drift(wide,loop.w_projector,W0),
                        final_W_sha256=data_sha256(loop.w_projector),B4_source_floor=source_B_floor_audit(require=True),
                        post_AB_current_floor=current_audit(require=True))
                    row["U_dynamic"]["role_crossover"]=role_crossover(row["U_dynamic"]["result"])
                    final_snapshot=core.export_runtime_state();final_pin=data_sha256(final_snapshot);final_owner=digest(core);final_weights=weight_pins(core);final_mem=memory_pin(core)
                    row["prefix_trace_protocol"]=dict(source_only=True,heldout_used_for_choice=False,source_prompt_inventory=[f.prompt for _,f in probe_which],
                        probe_selection="six canonical A controls plus four source-only V657 full-candidate lost prompt identities",
                        actual_wave_pair_boundaries=True,snapshot_bytes=sum(x["bytes"] for x in boundaries),prefix_count=len(boundaries)+1,
                        max_snapshot_bytes=4*1024**3,final_snapshot_sha=final_pin)
                    def restore_exact(snapshot,pin):
                        core.load_runtime_state(snapshot,remove_missing_attributes=True)
                        if digest(core)!=pin or data_sha256(snapshot)!=pin:raise RuntimeError("actual prefix snapshot restore failed")
                    for i,boundary in enumerate(list(boundaries)+[None]):
                        snapshot=final_snapshot if boundary is None else load_boundary(boundary)
                        pin=final_pin if boundary is None else boundary["snapshot_sha"]
                        restore_exact(snapshot,pin)
                        Wpin=weight_pins(core);source=memory_pin(core)
                        learn(False);role_switch("original")
                        x,y,t=capture(probe_which,f"{name}-source-prefix-{i:02d}")
                        raw=evaluate(source_cases,cache,max_tokens=4)
                        if weight_pins(core)!=Wpin or memory_pin(core)!=source:raise RuntimeError("source read probe changed learned state")
                        keys=eventful_keys(t["receipts"])
                        scores=[]
                        if x is not None:
                            eos=loop.token_to_col[core.eos_token_id]
                            refusal=loop.token_to_col[core.encode_text(REFUSAL)[0]]
                            for key,feature,target in zip(keys,x,y.tolist(),strict=True):
                                S=torch.cat([feature.double()@loop.w_projector[:,j:j+2048].double() for j in range(0,len(ids),2048)])
                                other=S.clone();other[target]=-torch.inf
                                if target!=eos:other[eos]=-torch.inf
                                rivals=int(other.argmax())
                                scores.append(dict(key=key,target_column=target,target=float(S[target]),eos=float(S[eos]),refusal_onset=float(S[refusal]),
                                    strongest_rival_column=rivals,strongest_rival=float(S[rivals]),first_argmax=int(S.argmax())))
                        prefix_rows.append(dict(prefix=i,snapshot_sha=pin,weights=Wpin,source=source,
                            boundary=None if boundary is None else {k:v for k,v in boundary.items() if k!="file"},
                            trace=t,source_raw=raw,actual_position_scores=scores,exact_prefix_restored=True))
                        restore_exact(snapshot,pin)
                    restore_exact(final_snapshot,final_pin)
                    if digest(core)!=final_owner or weight_pins(core)!=final_weights or memory_pin(core)!=final_mem:
                        raise RuntimeError("final wave owner not restored after prefix reads")
                    row["prefix_trace"]=prefix_rows
                    row["U_dynamic"]["prefix_final_restored"]=True
                    row["prefix_trace_protocol"]["source_probe_physical_ticks"]=sum(z["trace"]["capture_ticks"]+z["source_raw"]["physical_ticks"] for z in prefix_rows)
                    # Source-only first correct→wrong transition; not a monotone
                    # search and no held reserve labels enter its selection.
                    transitions=[]
                    for i in range(1,len(prefix_rows)):
                        prior={v["case_id"]:v for v in prefix_rows[i-1]["source_raw"]["rows"]}
                        for v in prefix_rows[i]["source_raw"]["rows"]:
                            if prior[v["case_id"]]["completed_correct"] and not v["completed_correct"]:
                                transitions.append(dict(prefix=i,case_id=v["case_id"],previous=prior[v["case_id"]]["decision_ids"],
                                    current=v["decision_ids"],previous_finish=prior[v["case_id"]]["finish_reason"],current_finish=v["finish_reason"]))
                    row["prefix_trace_protocol"]["source_first_losses"]=transitions
                    # If observed, two measured actual source teacher vectors
                    # x two snapshot W offline, separate from native free run.
                    if transitions:
                        loss=transitions[0];i=loss["prefix"];key=loss["case_id"].removeprefix("source-")
                        before=prefix_rows[i-1];after=prefix_rows[i]
                        a=loss["previous"];b=loss["current"]
                        pos=next((k for k in range(min(len(a),len(b))) if a[k]!=b[k]),min(len(a),len(b)))
                        def measured(z):
                            t=z["trace"]
                            with __import__("numpy").load(archive_base.parent/t["archive"]["file"],allow_pickle=False) as f:
                                Xall=torch.from_numpy(f["x"].copy());Yall=f["labels"].tolist()
                            keys=eventful_keys(t["receipts"])
                            hit=[j for j,k in enumerate(keys) if k[0]==key and k[1]==pos]
                            if len(hit)!=1:return None
                            return Xall[hit[0]],Yall[hit[0]]
                        xb=measured(before);xa=measured(after)
                        if xb is not None and xa is not None and xb[1]==xa[1]:
                            def load_i(j):
                                snap=final_snapshot if j==len(boundaries) else load_boundary(boundaries[j])
                                restore_exact(snap,prefix_rows[j]["snapshot_sha"])
                                return loop.w_projector.detach().clone()
                            Wa=load_i(i-1);Wb=load_i(i)
                            target=loop.token_to_col[xb[1]];eos=loop.token_to_col[core.eos_token_id]
                            refusal=loop.token_to_col[core.encode_text(REFUSAL)[0]]
                            matrix={}
                            for namex,(v,_) in (("before_read",xb),("after_read",xa)):
                                for namew,W in (("before_W",Wa),("after_W",Wb)):
                                    S=torch.cat([v.double()@W[:,j:j+2048].double() for j in range(0,len(ids),2048)])
                                    other=S.clone();other[target]=-torch.inf
                                    if target!=eos:other[eos]=-torch.inf
                                    rival=int(other.argmax())
                                    matrix[namex+"_"+namew]=dict(target=float(S[target]),eos=float(S[eos]),refusal_onset=float(S[refusal]),
                                        strongest_rival=float(S[rival]),rival_column=rival,winner=int(S.argmax()))
                            row["prefix_trace_protocol"]["offline_first_loss_score_matrix"]=dict(case_id=loss["case_id"],prefix=i,position=pos,
                                actual_measured_reads=True,not_native_generation=True,score_matrix=matrix)
                            restore_exact(final_snapshot,final_pin)
                    save()
                restore_AB();row["U_dynamic"]["AB_anchor_restored"]=True
                restore_B4();row["B4_anchor_restored"]=True;row["status"]="complete";restore();row["anchor_restored"]=True;save();continue
            for variant in ("fixed","dynamic"):
                restore_AB();ss={}
                XX=torch.cat([oldZ,XC]) if variant=="dynamic" else oldZ
                YY=torch.cat([oldY,YC]) if variant=="dynamic" else oldY
                with scope(ss,XX,YY) as rec:r=wave(Upairs);rr=list(rec)
                name2="U_"+variant
                row[name2]=dict(result=evaluate_all(),replay=[r],local_receipts=rr,certificate=ss,
                    audit=audit(rr,Wab),original_floor=floor_audit(),original_score_drift=full_score_drift(wide,loop.w_projector,W0),
                    final_W_sha256=data_sha256(loop.w_projector),B4_source_floor=source_B_floor_audit(require=True),
                    post_AB_current_floor=current_audit(require=variant=="dynamic"))
                row[name2]["role_crossover"]=role_crossover(row[name2]["result"])
                restore_AB();row[name2]["AB_anchor_restored"]=True;save()
            restore_B4();row["B4_anchor_restored"]=True
            row["status"]="complete";save()
        elif retention_scope_test:
            row["B4_retention_protocol"]["scope_test"]=True
            variants=(owner_crossover_arm,) if owner_crossover_test else ("scope",) if coordination_canary_test else ("stock","canonical","scope") if replication_test else ("canonical","scope")
            row["B4_retention_protocol"]["replication_test"]=replication_test
            row["B4_retention_protocol"]["coordination_canary_test"]=coordination_canary_test
            row["B4_retention_protocol"]["owner_crossover_test"]=owner_crossover_test
            if coordination_canary_test:
                row["B4_retention_protocol"]["canary_budget"]=8
                row["B4_retention_protocol"]["canary_prompts"]=[dict(case_id=c.case_id,prompt=c.prompt) for c in canary_cases]
                row["B4_retention_protocol"]["polarity_canary_test"]=polarity_canary_test
                if polarity_canary_test:row["B4_retention_protocol"]["polarity_prompts"]=[dict(case_id=c.case_id,prompt=c.prompt) for c in polarity_cases]
            for variant in variants:
                restore_B4();ss={}
                counts0=role_switch("original" if variant=="stock" else "evidence_training")
                try:
                    X=torch.cat([Z,ZB,ZS]) if variant=="scope" else torch.cat([Z,ZB])
                    Y=torch.cat([zy,zyB,zsY]) if variant=="scope" else torch.cat([zy,zyB])
                    with scope(ss,X,Y) as rec:r=wave(ab_mixed+Upairs);rr=list(rec)
                finally:counts1=role_switch("original")
                name2="mixed_"+variant
                row[name2]=dict(result=evaluate_all(),replay=[r],local_receipts=rr,certificate=ss,
                    audit=audit(rr,W4),original_floor=floor_audit(),
                    original_score_drift=full_score_drift(wide,loop.w_projector,W0),
                    final_W_sha256=data_sha256(loop.w_projector),B4_source_floor=source_B_floor_audit(require=True),
                    B4_scope_floor=scope_B_floor_audit(require=variant=="scope"),
                    training_evidence_counts={k:v-counts0.get(k,0) for k,v in counts1.items() if k.startswith("epistemic_") and v!=counts0.get(k,0)})
                row[name2]["role_crossover"]=role_crossover(row[name2]["result"])
                row[name2]["evidence_crossover"]=role_crossover(row[name2]["result"],"evidence")
                if owner_crossover_test:
                    mixed_snapshot=core.export_runtime_state();mixed_pin=data_sha256(mixed_snapshot)
                    mixed_anchor=digest(core);mixed_weights=weight_pins(core);mixed_mem=memory_pin(core)
                    Wm=loop.w_projector.detach().clone()
                    def restore_mixed():
                        core.load_runtime_state(mixed_snapshot,remove_missing_attributes=True)
                        if (digest(core)!=mixed_anchor or data_sha256(mixed_snapshot)!=mixed_pin or
                            weight_pins(core)!=mixed_weights or memory_pin(core)!=mixed_mem or not torch.equal(loop.w_projector,Wm)):
                            raise RuntimeError("exact mixed owner restore failed")
                    native_cells={}
                    for owner_name,owner_restore in (("B4",restore_B4),("mixed",restore_mixed)):
                        for weight_name,W in (("B4",W4),("mixed",Wm)):
                            owner_restore();role_switch("original")
                            rest=digest(core,omit_W=True);wp=weight_pins(core);mp=memory_pin(core)
                            with torch.no_grad():loop.w_projector.copy_(W)
                            after_weights=weight_pins(core)
                            if digest(core,omit_W=True)!=rest or mp!=memory_pin(core) or any(v!=after_weights[k] for k,v in wp.items() if k!="projector"):
                                raise RuntimeError("foreign non-projector mutation during crossover")
                            if after_weights["projector"]!=data_sha256(W):raise RuntimeError("projector crossover mismatch")
                            altered=digest(core);original=evaluate_all()
                            if digest(core)!=altered or weight_pins(core)!=after_weights or memory_pin(core)!=mp:
                                raise RuntimeError("crossed owner free evaluation changed state")
                            owner_restore()
                            native_cells[owner_name+"_"+weight_name]=dict(owner=owner_name,projector=weight_name,
                                non_projector_owner_sha=rest,weights=after_weights,source=mp,result=original,owner_restored=True)
                    restore_mixed()
                    if any(native_cells["B4_B4"]["result"][g]["rows"]!=v["rows"] for g,v in row["B4"]["result"].items()) or any(native_cells["mixed_mixed"]["result"][g]["rows"]!=v["rows"] for g,v in row[name2]["result"].items()):
                        raise RuntimeError("owner crossover diagonal raw mismatch")
                    row[name2]["owner_crossover"]=dict(cells=native_cells,matched_owner_restored=True,
                        source_pin=mem,B4_W_sha=data_sha256(W4),mixed_W_sha=data_sha256(Wm),
                        B4_snapshot_sha=b4pin,mixed_snapshot_sha=mixed_pin)
                if coordination_canary_test:
                    owner=digest(core);wp=weight_pins(core);mp=memory_pin(core)
                    base_variant="evidence_coordination" if polarity_canary_test else "evidence"
                    on_variant="evidence_polarity" if polarity_canary_test else "evidence_coordination"
                    try:
                        role_switch(base_variant);off=evaluate_all(True)
                        role_switch(on_variant);on=evaluate_all(True)
                        role_switch(base_variant);repeat=evaluate_all(True)
                    finally:role_switch("original")
                    if digest(core)!=owner or weight_pins(core)!=wp or memory_pin(core)!=mp:
                        raise RuntimeError("coordination/polarity canary altered native owner")
                    if any(off[g]["rows"]!=repeat[g]["rows"] for g in off):
                        raise RuntimeError("coordination/polarity off rerun mismatch")
                    if not polarity_canary_test and any(off[g]["rows"]!=v["rows"] for g,v in row[name2]["evidence_crossover"]["guarded"].items()):
                        raise RuntimeError("coordination baseline rerun mismatch")
                    row[name2]["polarity_crossover" if polarity_canary_test else "coordination_crossover"]=dict(off=off,on=on,off_repeat=repeat,owner=owner,weights=wp,source=mp,
                        baseline_variant=base_variant,intervention_variant=on_variant,exact_owner_restored=True,off_raw_parity=True)
                restore_B4();row[name2]["B4_anchor_restored"]=True;save()
            row["status"]="complete"
        elif retention_evidence_test:
            row["B4_retention_protocol"]["evidence_test"]=True
            for variant in ("stock","cue"):
                restore_B4();ss={}
                counts0=role_switch("evidence_training" if variant=="cue" else "original")
                try:
                    with scope(ss,torch.cat([Z,ZB]),torch.cat([zy,zyB])) as rec:
                        r=wave(ab_mixed+Upairs);rr=list(rec)
                finally:counts1=role_switch("original")
                name2="mixed_"+variant
                row[name2]=dict(result=evaluate_all(),replay=[r],local_receipts=rr,certificate=ss,
                    audit=audit(rr,W4),original_floor=floor_audit(),
                    original_score_drift=full_score_drift(wide,loop.w_projector,W0),
                    final_W_sha256=data_sha256(loop.w_projector),B4_source_floor=source_B_floor_audit(require=True),
                    training_evidence_counts={k:v-counts0.get(k,0) for k,v in counts1.items() if k.startswith("epistemic_") and v!=counts0.get(k,0)})
                row[name2]["role_crossover"]=role_crossover(row[name2]["result"])
                row[name2]["evidence_crossover"]=role_crossover(row[name2]["result"],"evidence")
                restore_B4();row[name2]["B4_anchor_restored"]=True;save()
            row["status"]="complete"
        elif retention_order_test:
            row["B4_retention_protocol"]["ordering_test"]=True
            for order,lessons in (("U_first",mixed),("U_last",ab_mixed+Upairs)):
                restore_B4();ss={}
                with scope(ss,torch.cat([Z,ZB]),torch.cat([zy,zyB])) as rec:
                    r=wave(lessons);rr=list(rec)
                name2="mixed_"+order
                row[name2]=dict(result=evaluate_all(),replay=[r],local_receipts=rr,certificate=ss,
                    audit=audit(rr,W4),original_floor=floor_audit(),
                    original_score_drift=full_score_drift(wide,loop.w_projector,W0),
                    final_W_sha256=data_sha256(loop.w_projector),B4_source_floor=source_B_floor_audit(require=True))
                row[name2]["role_crossover"]=role_crossover(row[name2]["result"])
                restore_B4();row[name2]["B4_anchor_restored"]=True;save()
            row["status"]="complete"
        else:
            with scope(summary,Z,zy) as rec:
                r=wave(mixed);rr=list(rec)
            drift=full_score_drift(wide,loop.w_projector,W0)
            if blend is None and drift>2e-6:raise RuntimeError("exact cumulative score drift")
            row["mixed"]=dict(result=evaluate_all(),replay=[r],local_receipts=rr,certificate=summary,
                audit=audit(rr,W4),original_floor=floor_audit(),original_score_drift=drift,
                final_W_sha256=data_sha256(loop.w_projector))
            if role_switch is not None:row["mixed"]["role_crossover"]=role_crossover(row["mixed"]["result"]);save()
            if retain_b4:
                row["mixed"]["B4_source_floor"]=source_B_floor_audit()
                restore_B4();row["mixed"]["B4_anchor_restored"]=True;save()
                protected_summary={}
                with scope(protected_summary,torch.cat([Z,ZB]),torch.cat([zy,zyB])) as rec:
                    r=wave(mixed);rr=list(rec)
                row["mixed_B_protected"]=dict(result=evaluate_all(),replay=[r],local_receipts=rr,
                    certificate=protected_summary,audit=audit(rr,W4),original_floor=floor_audit(),
                    original_score_drift=full_score_drift(wide,loop.w_projector,W0),
                    final_W_sha256=data_sha256(loop.w_projector),B4_source_floor=source_B_floor_audit(require=True))
                row["mixed_B_protected"]["role_crossover"]=role_crossover(row["mixed_B_protected"]["result"])
                restore_B4();row["mixed_B_protected"]["B4_anchor_restored"]=True;save()
            row["status"]="complete"
        del W4
        restore();row["anchor_restored"]=True;save()
    restore_storage();loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled,loop.projector_updates_enabled=old_flags
    state["coupled_anchor_restored"]=True;save()

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6273]);p.add_argument("--blends",type=float,nargs="+",default=[1.])
    p.add_argument("--slab",action="store_true")
    a=p.parse_args()
    if not all(0<=b<=1 for b in a.blends) or len(set(a.blends))!=len(a.blends):raise ValueError("invalid unique blend inventory")
    torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        fresh=seed!=6273;path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=new_facts() if fresh else b_facts(),b_held=new_held() if fresh else b_held(),local_protocol=partial(protocol,archive_base=path,fresh=fresh,blends=a.blends,slab=a.slab))
        d=json.loads(path.read_text());print(seed,d["status"],d.get("coupled_protocol",{}).get("selected_dose"),{k:(v["status"],{g:h["completed_correct"] for g,h in v.get("mixed",{}).get("result",{}).items()}) for k,v in d.get("coupled_arms",{}).items()},flush=True)
if __name__=="__main__":main()
