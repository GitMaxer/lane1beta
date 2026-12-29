#!/usr/bin/env python3
"""Actual same-owner acquired-A -> unseen-B source learning, matched replay fits.

Preregister A gate and B prompts. A uses replicated V609 known sensory-role
map; after acquired-A gate, a train-only contextual anchor map from A input
contrasts admits new B identities without ever seeing B filler vectors.
No target/symbol enters open-role inference or free generation.
"""
from __future__ import annotations
import argparse,json,random,shutil,sys,tempfile,time
from dataclasses import replace
from datetime import date
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language import query_preparation as qp
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_language_source_v591 import facts
from tools.probes.native_margin_geometry_v597 import inventory,save_features
from tools.probes.native_phase_calibration_v607 import calibrate
from tools.probes.native_role_phase_v609 import heldouts as A_reserves
from tools.probes.native_open_role_v611 import FORMS,TRAIN
from tools.probes.native_crossform_role_v612 import RESERVE as B_reserves
from tools.probes.deep_research.native_role_phase_resolver import fit_role_vectors,resolve_role_phase
from tools.probes.deep_research.native_contextual_role import fit_role_anchors,crossform_role_phase
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import SourceFact,observe_source_fact
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.native_full_vocab_retention import digest,check_vocab,training_arrays,raw_train_joint_margins
from tools.probes.deep_research.native_mode_generation import evaluate_mode
from tools.probes.deep_research.native_convex_margin import convex_margin_sphere_fit

B={20:"Ca",29:"Cu",35:"Br",47:"Ag",53:"I",82:"Pb"}
B_URL="https://iupac.org/what-we-do/periodic-table-of-elements/"
B_PUB="2022-05-04"
def b_facts():
    return tuple(SourceFact((str(n),"chemical-symbol","IUPAC"),"IUPAC",B_URL,B_PUB,
                date.fromisoformat(B_PUB).toordinal(),f"What is the chemical symbol for element {n}?"," "+sym) for n,sym in B.items())

def held_B():
    # Three independently declared B case families, including a contextual
    # audit refusal control. None is ever used to train teacher features.
    return tuple(GenerationCase(f"B-{n}-{i}",f"B-{i}",B_reserves[i].format(n=n),(sym,))
                 for n,sym in B.items() for i in (0,1,3))

def run(seed,assets,out,*,priority=False,b_hippocampus_only=False,eos_factor=False,local_protocol=None,b_source=None,b_held=None,source_stage_probe=None,role_variant=False,scope_variant=False,evidence_variant=False,coordination_variant=False,polarity_variant=False):
    if polarity_variant and not coordination_variant:raise ValueError("polarity transport requires coordination evidence")
    if coordination_variant and not evidence_variant:raise ValueError("coordination cue requires source evidence")
    if evidence_variant and not scope_variant:raise ValueError("source evidence needs scope admission")
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    t0=time.monotonic();state=dict(seed=seed,status="in_progress",release_permitted=False,
                                   A_gate_required=12,B_preexisting_behavior="measure_before_learning",priority_protocol=priority,B_training_module_policy="hippocampus_only" if b_hippocampus_only else "hippocampus_spiking",eos_factor_protocol=eos_factor)
    def save():out.write_text(json.dumps(state,indent=2)+"\n")
    with tempfile.TemporaryDirectory(prefix="v613-open-role-continual-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for n in ("vocab.json","merges.txt"):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        original=qp.phase_innovations
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3
            ids=tuple(sorted(core._id_to_token_raw));core.spiking_language_loop.ensure_tokens(ids);assert len(ids)==50257
            old,new,train_A,_=inventory();Aheld=tuple(c for c in A_reserves() if not c.case_id.startswith("ood-"))
            Bfacts=b_facts() if b_source is None else tuple(b_source);Bheld=held_B() if b_held is None else tuple(b_held)
            train_B=tuple((f"{f.key[0]}-{i}",replace(f,prompt=p)) for f in Bfacts for i,p in enumerate(
                (f.prompt,f"Element {f.key[0]}: state its chemical symbol.")))
            state.update(A_train=[dict(key=k,prompt=f.prompt,source_record_sha=f.digest()) for k,f in train_A],
                         B_train=[dict(key=k,prompt=f.prompt,source_record_sha=f.digest()) for k,f in train_B],
                         A_heldout=[dict(case_id=c.case_id,prompt=c.prompt,accepted=c.accepted) for c in Aheld],
                         B_heldout=[dict(case_id=c.case_id,prompt=c.prompt,accepted=c.accepted) for c in Bheld],
                         B_source_url=Bfacts[0].url if len({f.url for f in Bfacts})==1 else None,
                         B_source_provenance=[dict(key=f.key,url=f.url,publication=f.publication,source_record_sha=f.digest()) for f in Bfacts],
                         vocab_count=len(ids),sensory_calibration=calibrate(core,train_A));save()
            prompts=[f.prompt for key,f in train_A if key.endswith("-0")]
            vec=np.stack([torch.stack([core.get_vec64(t) for t in core.encode_text(p)]).numpy() for p in prompts])
            slot,known=fit_role_vectors(vec,core.voice_phase_map);phase_sha=data_sha256(core.voice_phase_map)
            control=dict(anchors=None,counts={},variant="original")
            def wrapper(token_vectors,phase):
                if data_sha256(phase)!=phase_sha:raise RuntimeError("phase calibration pin drift")
                if control["variant"]=="scoped":
                    from tools.probes.deep_research.native_contextual_role import _fingerprints
                    from tools.probes.deep_research.native_scope_signed_intent import locate_signed_scope
                    from ziwago.cognition.language.query_preparation import _unit_np
                    tok=_fingerprints(token_vectors)
                    if any(t in control["scope_boundaries"] for t in tok[:-1]):
                        j,info=locate_signed_scope(token_vectors,control["scope_anchors"],control["scope_guard"],
                           control["scope_boundaries"],control["scope_intent"])
                        status="scoped_"+info["status"]
                        control["counts"][status]=control["counts"].get(status,0)+1
                        if j is None:return original(token_vectors,phase)
                        center=phase["center"].detach().cpu().numpy();rms=phase["rms"].detach().cpu().numpy()
                        if not 0<=slot<len(rms) or rms[slot]<=0:raise ValueError("scope calibration mismatch")
                        residual=np.zeros_like(center);residual[slot]=(_unit_np(np.asarray(token_vectors)[j])-center[slot])*rms[slot]
                        return residual,j-slot
                resolved,info=resolve_role_phase(token_vectors,phase,slot,known)
                status="known_"+info["status"]
                if resolved is None and info["status"]=="missing" and control["anchors"] is not None:
                    if control["variant"]=="guarded":
                        from tools.probes.deep_research.native_role_context_guard import guarded_crossform_phase
                        resolved,info=guarded_crossform_phase(token_vectors,phase,control["guarded_anchors"],control["context_guard"])
                        status="guarded_open_"+info["status"]
                    else:
                        resolved,info=crossform_role_phase(token_vectors,phase,control["anchors"])
                        status="open_"+info["status"]
                control["counts"][status]=control["counts"].get(status,0)+1
                return resolved if resolved is not None else original(token_vectors,phase)
            def evidence_wrapper(token_vectors,phase):
                if control["variant"] not in ("evidence","evidence_training","evidence_coordination","evidence_polarity"):
                    return wrapper(token_vectors,phase)
                from tools.probes.deep_research.native_evidence_phase import evidence_status,inject_evidence
                info=evidence_status(token_vectors,role=control["scope_anchors"],guard=control["scope_guard"],
                    boundaries=control["scope_boundaries"],intent=control["scope_intent"],inventory=control["source_inventory"],
                    coordination=control["coordination"] if control["variant"] in ("evidence_coordination","evidence_polarity") else None)
                polarity_position=None
                if control["variant"]=="evidence_polarity" and not info["multiclause"]:
                    from tools.probes.deep_research.native_guarded_role_polarity import locate_guarded_polarity
                    jp,pr=locate_guarded_polarity(token_vectors,control["polarity"],control["scope_guard"])
                    k="polarity_"+pr["status"];control["counts"][k]=control["counts"].get(k,0)+1
                    if jp is not None:
                        polarity_position=jp
                        supported=control["source_inventory"].observe_role(token_vectors,jp,local_status="unique")
                        info=dict(info,support=supported,role=dict(status="unique",polarity=pr),position=jp,
                            admitted=supported["status"] in ("unobserved","conflicting"))
                label="epistemic_"+info["support"]["status"]+"_"+info["role"]["status"]+("_cue" if info["admitted"] else "_stock")
                control["counts"][label]=control["counts"].get(label,0)+1
                if info["coordination"] is not None:
                    k="coordination_"+info["coordination"]["status"]
                    control["counts"][k]=control["counts"].get(k,0)+1
                variant=control["variant"]
                # During matched training keep ordinary original path; during
                # evidence free-generation preserve V639 scoped baseline.
                control["variant"]="original" if variant=="evidence_training" else "scoped"
                try:
                    if polarity_position is None:r,shift=wrapper(token_vectors,phase)
                    else:
                        from ziwago.cognition.language.query_preparation import _unit_np
                        if data_sha256(phase)!=phase_sha:raise RuntimeError("polarity phase calibration pin drift")
                        center=phase["center"].detach().cpu().numpy();rms=phase["rms"].detach().cpu().numpy()
                        r=np.zeros_like(center);r[slot]=(_unit_np(np.asarray(token_vectors)[polarity_position])-center[slot])*rms[slot]
                        shift=polarity_position-slot
                finally:control["variant"]=variant
                return inject_evidence(r,shift,phase,slot,admitted=info["admitted"])
            qp.phase_innovations=evidence_wrapper if evidence_variant else wrapper
            loop=core.spiking_language_loop
            learning_flags=((core,"learning_enabled"),(core.life,"learning_enabled"),(loop,"learning_enabled"))
            saved_flags=[getattr(o,n) for o,n in learning_flags]
            if not all(type(v) is bool for v in saved_flags):raise RuntimeError("native learning flag schema")
            def learn(on):
                for (o,n),v in zip(learning_flags,saved_flags,strict=True):setattr(o,n,v if on else False)
                core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            def observe(data,label):
                h=core.life.hippo.episodic;d=h.vsa_dht
                w=VersionedExactDHT(d,scope=data_sha256(("IUPAC V613",seed,label)),quiescent=True)
                j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True);heads={};obs=[]
                for f in data:
                    o=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,
                        previous=heads.get(f.key),modules=("hippocampus",) if label=="B" and b_hippocampus_only else ("hippocampus","spiking"),query_mode="phase",disposable=True)
                    r=o["row"];heads[f.key]=r.version_sha256
                    obs.append(dict(key=f.key,version=r.version_sha256,eid=r.claim.native_episode_id,
                         physical_ticks=o["physical_ticks"],actual_updates=o["train_report"]["spiking_token_updates"]))
                    if label=="B" and source_stage_probe is not None:
                        state.setdefault("B_stage_trace",[]).append(source_stage_probe(core,"B_"+str(f.key[0])))
                w.close(d,expected_revision=w.revision)
                state[label+"_source_observations"]=obs;state[label+"_training_ticks"]=sum(r["physical_ticks"] for r in obs);save()
            def capture(train,cache,label,anchor):
                owner=digest(core);receipts=[]
                for k,f in train:
                    xs,ys,r=capture_sequence(core,f,ids,cache,query_mode="phase");r["key"]=k;receipts.append((xs,ys,r))
                    if digest(core)!=owner:raise RuntimeError("same owner capture drift")
                x,y=training_arrays(receipts)
                state[label+"_capture_receipts"]=[r[2] for r in receipts]
                state[label+"_capture_ticks"]=sum(r[2]["physical_ticks"] for r in receipts)
                state[label+"_feature_archive"]=save_features(out.with_name(out.stem+"-"+label+"-features.npz"),
                     x,y,state[label+"_capture_receipts"],data_sha256(anchor));save()
                return x,y
            def evaluate(cases,cache,*,max_tokens=4):
                owner=digest(core);prior=dict(control["counts"]);r=evaluate_mode(core,cases,"phase",cache=cache,max_tokens=max_tokens)
                if digest(core)!=owner:raise RuntimeError("same owner free evaluation drift")
                r["role_resolution_counts"]={k:v-prior.get(k,0) for k,v in control["counts"].items()}
                return r
            observe(old+new,"A")
            learn(False);check_vocab(core,ids)
            initW=loop.w_projector.detach().clone();before=digest(core,omit_W=True)
            with ExternalEvaluationBackupCache() as cache:
                xA,yA=capture(train_A,cache,"A_pre",initW)
                WA,_,certificate=convex_margin_sphere_fit(initW,xA,yA,ids,eos=core.eos_token_id,radius_cap=1.25)
                state["A_acquire_fit"]=certificate
                with torch.no_grad():loop.w_projector.copy_(WA)
                if digest(core,omit_W=True)!=before:raise RuntimeError("acquire candidate changed physiology")
                del xA,yA,initW,WA
                state["A_pre"]=evaluate(Aheld,cache);state["A_weight_sha256"]=data_sha256(loop.w_projector);save()
                if state["A_pre"]["completed_correct"]!=len(Aheld):
                    state.update(status="held_A_gate",seconds=time.monotonic()-t0);save();return
                # Only after the acquired A gate fit the open context using
                # A inputs exclusively; B tokens and answers are not read.
                pin=digest(core)
                with core.evaluation_context(external_backup_cache=cache):
                    forms=[[torch.stack([core.get_vec64(t) for t in core.encode_text(form.format(n=n))]).numpy()
                              for n in TRAIN] for form in FORMS]
                    control["anchors"]=fit_role_anchors(forms,slot)
                if digest(core)!=pin:raise RuntimeError("context calibration altered acquired owner")
                state["open_anchor_calibration"]=dict(forms=FORMS,train_values=TRAIN,model=str(control["anchors"]),answer_used=False,B_filler_used=False)
                if role_variant:
                    from tools.probes.native_role_context_audit_v632 import EXPANDED_FORMS,NEGATIVE_TRAIN
                    from tools.probes.deep_research.native_role_context_guard import fit_context_guard
                    pin=digest(core)
                    with core.evaluation_context(external_backup_cache=cache):
                        def vec(p):return torch.stack([core.get_vec64(t) for t in core.encode_text(p)]).numpy()
                        expanded=[[vec(f.format(n=n)) for n in TRAIN] for f in EXPANDED_FORMS]
                        negative=[vec(f.format(n=n)) for f in NEGATIVE_TRAIN for n in TRAIN]
                        control["guarded_anchors"]=fit_role_anchors(expanded,slot)
                        control["context_guard"]=fit_context_guard([v for form in expanded for v in form],negative)
                    if digest(core)!=pin:raise RuntimeError("guarded context calibration altered acquired owner")
                    state["role_variant_calibration"]=dict(forms=EXPANDED_FORMS,negative_forms=NEGATIVE_TRAIN,
                       train_values=TRAIN,answer_used=False,B_filler_used=False,marker_count=len(control["context_guard"].markers),
                       guarded_model=str(control["guarded_anchors"]),guard=str(control["context_guard"]))
                if scope_variant:
                    if not role_variant:raise ValueError("scoped intervention needs role variant admission")
                    from tools.probes.native_role_scope_contrast_v636 import SCOPE_FORMS
                    from tools.probes.native_scope_signed_intent_audit_v638 import POS,NEG,split
                    from tools.probes.deep_research.native_contextual_role import _fingerprints
                    from tools.probes.deep_research.native_scope_signed_intent import fit_signed_scope_intent
                    pin=digest(core)
                    with core.evaluation_context(external_backup_cache=cache):
                        def scope_vec(p):return torch.stack([core.get_vec64(t) for t in core.encode_text(p)]).numpy()
                        scope_forms=EXPANDED_FORMS+SCOPE_FORMS
                        scoped=[[scope_vec(f.format(n=n)) for n in TRAIN] for f in scope_forms]
                        boundaries=sorted({_fingerprints(group[0])[-1] for group in scoped})
                        negatives=[scope_vec(f.format(n=n)) for f in NEGATIVE_TRAIN for n in TRAIN]
                        scope_guard=fit_context_guard([v for group in scoped for v in group],negatives)
                        def family(f,idx):
                            out=[]
                            for i,n in enumerate(TRAIN):
                                m=TRAIN[(i+1)%len(TRAIN)]
                                clauses=split(scope_vec(f.format(n=n,m=m)),boundaries)
                                if idx>=len(clauses):raise RuntimeError("observed training boundary mismatch")
                                out.append(clauses[idx])
                            return out
                        signed=fit_signed_scope_intent([family(f,i) for f,i in POS],[family(f,i) for f,i in NEG])
                        control.update(scope_anchors=fit_role_anchors(scoped,slot),scope_guard=scope_guard,
                            scope_boundaries=boundaries,scope_intent=signed)
                    if digest(core)!=pin:raise RuntimeError("scope calibration altered acquired owner")
                    state["scope_variant_calibration"]=dict(forms=scope_forms,positive_scope_forms=POS,negative_scope_forms=NEG,
                        train_values=TRAIN,answer_used=False,B_filler_used=False,observed_boundaries=boundaries,
                        context_guard=str(scope_guard),signed_intent=str(signed),model=str(control["scope_anchors"]))
                if coordination_variant:
                    from tools.probes.native_role_coordination_v649 import POS as COORD_POS,NEG as COORD_NEG
                    from tools.probes.deep_research.native_role_coordination import fit_coordination
                    pin=digest(core)
                    with core.evaluation_context(external_backup_cache=cache):
                        combos=[(n,m) for n in TRAIN[:3] for m in TRAIN[3:]]
                        def coord_group(f):return [scope_vec(f.format(n=n,m=m)) for n,m in combos]
                        control["coordination"]=fit_coordination([coord_group(f) for f in COORD_POS],[coord_group(f) for f in COORD_NEG])
                    if digest(core)!=pin:raise RuntimeError("coordination calibration changed native owner")
                    state["coordination_calibration"]=dict(positive=COORD_POS,negative=COORD_NEG,train_values=TRAIN,train_combinations=combos,
                        answer_used=False,B_filler_used=False,heldout_used=False,model=str(control["coordination"]))
                if polarity_variant:
                    from tools.probes.native_role_coordination_polarity_v651 import AMB as POL_AMB,FIRST as POL_FIRST,SECOND as POL_SECOND
                    from tools.probes.deep_research.native_guarded_role_polarity import fit_guarded_polarity
                    pin=digest(core)
                    with core.evaluation_context(external_backup_cache=cache):
                        control["polarity"]=fit_guarded_polarity([coord_group(f) for f in POL_AMB],[coord_group(f) for f in POL_FIRST],[coord_group(f) for f in POL_SECOND])
                    if digest(core)!=pin:raise RuntimeError("polarity calibration changed native owner")
                    state["polarity_calibration"]=dict(ambiguous=POL_AMB,first_live=POL_FIRST,second_live=POL_SECOND,train_values=TRAIN,
                        train_combinations=combos,answer_used=False,B_filler_used=False,heldout_used=False,model=str(control["polarity"]))
                def role_switch(name):
                    names=(("original","guarded","scoped") if scope_variant else ("original","guarded"))
                    if evidence_variant:names+=("evidence","evidence_training")
                    if coordination_variant:names+=("evidence_coordination",)
                    if polarity_variant:names+=("evidence_polarity",)
                    if not role_variant or name not in names:raise ValueError("unapproved role intervention")
                    if name.startswith("evidence") and "source_inventory" not in control:raise RuntimeError("unobserved source evidence inventory")
                    pin=digest(core);control["variant"]=name
                    if digest(core)!=pin:raise RuntimeError("role intervention altered physical owner")
                    return dict(control["counts"])
                state["A_pre_open"]=evaluate(Aheld,cache);state["B_pre"]=evaluate(Bheld,cache);save()
                acquiredW=loop.w_projector.detach().clone() if priority else None
                if state["A_pre_open"]["completed_correct"]!=len(Aheld):
                    state.update(status="held_A_gate_after_open_context",seconds=time.monotonic()-t0);save();return
            # Actual B teacher wave into same acquired owner, no reload of
            # A or target-driven source selection. A replay claim comes later.
            if source_stage_probe is not None:
                state["B_stage_trace"]=[source_stage_probe(core,"pre_B")];save()
            learn(True);observe(Bfacts,"B");learn(False);check_vocab(core,ids)
            if evidence_variant:
                from tools.probes.deep_research.native_role_source_support import RoleSource,RoleSourceInventory
                from tools.probes.deep_research.native_contextual_role import _fingerprints
                from tools.probes.deep_research.native_evidence_phase import evidence_cue
                # Use ordered actual source receipt heads (last per key).
                # No target symbols or raw model output in cue source fit.
                heads={str(r["key"][0]):r["version"] for label in ("A","B") for r in state[label+"_source_observations"]}
                pin=digest(core)
                with core.evaluation_context():
                    source_rows=[]
                    for key,head in heads.items():
                        v=torch.stack([core.get_vec64(t) for t in core.encode_text(FORMS[0].format(n=key))]).numpy()
                        source_rows.append(RoleSource(key,_fingerprints(v)[slot],head))
                    control["source_inventory"]=RoleSourceInventory.from_rows(source_rows)
                if digest(core)!=pin:raise RuntimeError("source evidence inventory altered owner")
                site,vector=evidence_cue(core.voice_phase_map,slot)
                state["evidence_calibration"]=dict(active_source_heads=heads,role_receipts=[r.__dict__ for r in source_rows],
                    source_inventory_sha=data_sha256(tuple((r.key,r.role,r.head) for r in source_rows)),cue_site=site,cue_sha=data_sha256(torch.from_numpy(vector)),
                    cue_norm=float(np.linalg.norm(vector)),answer_used=False,heldout_used=False,forced_output=False)
                save()
            if b_hippocampus_only and data_sha256(loop.w_projector)!=state["A_weight_sha256"]:
                raise RuntimeError("hippocampus-only B training changed acquired native W")
            postW=loop.w_projector.detach().clone();post=digest(core);nonW=digest(core,omit_W=True)
            state["B_post_weight_sha256"]=data_sha256(postW);state["arms"]={};state["fit"]={}
            with ExternalEvaluationBackupCache() as cache:
                def pair(arm):
                    state["arms"][arm]=dict(A=evaluate(Aheld,cache),B=evaluate(Bheld,cache));save()
                pair("native_B")
                if local_protocol is not None:
                    local_protocol(core=core,ids=ids,train_A=train_A,Bfacts=Bfacts,Aheld=Aheld,Bheld=Bheld,
                                   learn=learn,evaluate=evaluate,cache=cache,state=state,save=save,**({"role_switch":role_switch} if role_variant else {}))
                    if control["variant"]!="original":raise RuntimeError("role variant not restored")
                    state.update(status="complete",post_B_anchor_restored=True,seconds=time.monotonic()-t0);save()
                    return
                if priority:
                    with torch.no_grad():loop.w_projector.copy_(acquiredW)
                    if digest(core,omit_W=True)!=nonW or data_sha256(loop.w_projector)!=state["A_weight_sha256"]:
                        raise RuntimeError("actual old-W restoration control mismatch")
                    pair("post_B_physiology_pre_B_acquired_W")
                    with torch.no_grad():loop.w_projector.copy_(postW)
                    if digest(core)!=post:raise RuntimeError("postB source anchor restore failed")
                xB,yB=capture(train_B,cache,"B_post",postW)
                xA,yA=capture(train_A,cache,"A_post",postW)
                arms=[("B_only",xB,yB,None)]
                if not eos_factor:arms.append(("joint_replay",torch.cat((xA,xB)),tuple(yA)+tuple(yB),None))
                if priority:arms.append(("A_priority",torch.cat((xA,xB)),tuple(yA)+tuple(yB),{i:.1 for i in range(len(xA))}))
                for arm,x,y,floor in arms:
                    W,_,fit=convex_margin_sphere_fit(postW,x,y,ids,eos=core.eos_token_id,radius_cap=1.25,priority_floor=floor)
                    if floor is not None and not fit["priority_feasible"]:
                        state["fit"][arm]=fit;state["A_priority_withheld"]=True;save();continue
                    fit["A_post_margins"]=raw_train_joint_margins(W,xA,yA,ids,core.eos_token_id)
                    fit["B_post_margins"]=raw_train_joint_margins(W,xB,yB,ids,core.eos_token_id)
                    with torch.no_grad():loop.w_projector.copy_(W)
                    if digest(core,omit_W=True)!=nonW:raise RuntimeError("candidate altered non-W physiology")
                    pair(arm);state["fit"][arm]=fit;save()
                    with torch.no_grad():loop.w_projector.copy_(postW)
                    if digest(core)!=post:raise RuntimeError("post-B anchor restore failed")
                    if eos_factor and arm=="B_only":
                        eos_col=ids.index(core.eos_token_id)
                        # Actual native readout factors on same owner, not an
                        # EOS score offset or mask. Each candidate column is
                        # exactly from the actual fitted W or the source W.
                        for name in ("B_candidate_EOS_only","B_candidate_content_only"):
                            with torch.no_grad():
                                if name.endswith("EOS_only"):
                                    loop.w_projector[:,eos_col].copy_(W[:,eos_col])
                                else:
                                    loop.w_projector.copy_(W)
                                    loop.w_projector[:,eos_col].copy_(postW[:,eos_col])
                            if digest(core,omit_W=True)!=nonW:raise RuntimeError("factor altered non-W physiology")
                            state.setdefault("factor_W_sha256",{})[name]=data_sha256(loop.w_projector)
                            pair(name)
                            with torch.no_grad():loop.w_projector.copy_(postW)
                            if digest(core)!=post:raise RuntimeError("factor anchor restoration failed")
                state.update(status="complete",post_B_anchor_restored=True,seconds=time.monotonic()-t0);save()
        finally:qp.phase_innovations=original;core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6091]);p.add_argument("--priority",action="store_true");p.add_argument("--b-hippocampus-only",action="store_true");p.add_argument("--eos-factor",action="store_true")
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json";run(seed,a.assets,path,priority=a.priority,b_hippocampus_only=a.b_hippocampus_only,eos_factor=a.eos_factor);d=json.loads(path.read_text())
        print(seed,d["status"],d.get("A_pre",{}).get("completed_correct"),[(k,v["A"]["completed_correct"],v["B"]["completed_correct"]) for k,v in d.get("arms",{}).items()],flush=True)
if __name__=="__main__":main()
