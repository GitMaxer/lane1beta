#!/usr/bin/env python3
"""Actual fixed-owner full source capture order crossover, V665."""
from __future__ import annotations

import argparse,json,random,shutil,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_language_source_v591 import facts,STABLE
from tools.probes.native_phase_calibration_v607 import calibrate
from tools.probes.native_split_local_v619 import memory_pin,U_TRAIN,REFUSAL
from tools.probes.native_full_vocab_retention import digest,check_vocab,training_arrays
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.native_margin_geometry_v597 import save_features
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import observe_source_fact
from tools.probes.deep_research.native_event_recovery import weight_pins
from tools.probes.deep_research.native_convex_margin import convex_margin_sphere_fit
from tools.probes.deep_research.native_source_state_admission import eventful_keys,full_source_gaps,source_state_admission
from tools.probes.deep_research.native_source_reject_priority import source_priority
from tools.probes.deep_research.native_source_stream_receipt_contract import ReceiptQualifiedSourceStream


def behavior_cases(train):
    from ziwago.evaluation.native_generation_probe import GenerationCase
    K=tuple(GenerationCase("K-"+k,"source_canonical",f.prompt,(f.answer.strip(),)) for k,f in train)
    R=tuple(GenerationCase("R-"+k,"source_relocated",f"For element {f.key[0]}, write its chemical symbol.",(f.answer.strip(),)) for k,f in train)
    T=tuple(GenerationCase(f"T-{i}","trained_refusal",p,(REFUSAL,)) for i,p in enumerate(U_TRAIN[:2]))
    U=tuple(GenerationCase(f"U-{n}","fresh_unknown",f"Which chemical symbol is assigned to atomic number {n}?",(REFUSAL,)) for n in (2,8,10,26,52,79))
    if len({c.prompt for c in K+R+T+U})!=20:raise ValueError("behavior case overlap")
    return dict(K=K,R=R,T=T,U=U)

def run(seed,assets,out,*,early_stop=False,fresh_source=False,behavior_canary=False,crossover_callback=None,lesson_callback=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    t0=time.monotonic();state=dict(seed=seed,status="in_progress",release_permitted=False,early_stop_experiment=early_stop,fresh_source=fresh_source,behavior_canary=behavior_canary,candidate_mode="unknown_two")
    def save():out.write_text(json.dumps(state,indent=2)+"\n")
    save()
    with tempfile.TemporaryDirectory(prefix="v665-source-order-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for n in ("vocab.json","merges.txt"):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3
            ids=tuple(sorted(core._id_to_token_raw));loop=core.spiking_language_loop
            loop.ensure_tokens(ids);assert len(ids)==50257
            old,new=facts();current=tuple(new)+tuple(f for f in old if int(f.key[0]) in STABLE)
            if fresh_source:
                from tools.probes.native_role_crossover_v635 import inventory
                current=inventory()[0]
            train=tuple((f"{f.key[0]}-0",f) for f in current)
            mapping=dict(train);order=tuple(mapping)
            state.update(source_inventory=[dict(key=k,prompt=f.prompt,source_record_sha256=f.digest()) for k,f in train],
                         calibration=calibrate(core,train),vocab_count=len(ids),heldout_used=False)
            h=core.life.hippo.episodic;d=h.vsa_dht
            w=VersionedExactDHT(d,scope=data_sha256(("IUPAC V665",seed)),quiescent=True)
            j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True);observations=[]
            for f in current:
                o=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,
                    previous=None,modules=("hippocampus","spiking"),query_mode="phase",disposable=True)
                r=o["row"];observations.append(dict(key=f.key,version=r.version_sha256,physical_ticks=o["physical_ticks"],
                             actual_updates=o["train_report"]["spiking_token_updates"]))
                state["source_observations"]=observations;save()
            w.close(d,expected_revision=w.revision)
            flags=((core,"learning_enabled"),(core.life,"learning_enabled"),(loop,"learning_enabled"))
            saved=[getattr(o,n) for o,n in flags]
            def learn(on):
                for (o,n),v in zip(flags,saved,strict=True):setattr(o,n,v if on else False)
                core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            learn(False);check_vocab(core,ids)
            loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True
            # Encode all prospective teacher material before taking any owner pin.
            pairs=[TokenizedDialogPair("research:refusal_input_lesson",core.encode_text(p),core.encode_text(REFUSAL)) for p in U_TRAIN[:2]]
            state["U_lessons"]=list(U_TRAIN[:2]);state["capture"]={}
            def pins():
                return dict(owner=digest(core),weights=weight_pins(core),source=memory_pin(core))
            def capture(label,keys):
                pin=pins();records=[];capture_start=time.monotonic()
                with ExternalEvaluationBackupCache() as cache:
                    for key in keys:
                        if pins()!=pin:raise RuntimeError("before-capture candidate pin drift")
                        x,y,r=capture_sequence(core,mapping[key],ids,cache,query_mode="phase");r["key"]=key
                        if pins()!=pin:raise RuntimeError("after-capture candidate pin drift")
                        records.append((x,y,r))
                X,Y=training_arrays(records)
                receipts=[r[2] for r in records]
                m=dict(order=list(keys),pins=pin,pin_before_after_each=True,receipts=receipts,
                       capture_ticks=sum(r["physical_ticks"] for r in receipts),rows=len(Y))
                m["archive"]=save_features(out.with_name(f"{out.stem}-{label}.npz"),X,Y,receipts,pin["weights"]["projector"])
                C,R=full_source_gaps(loop.w_projector,X,torch.tensor([loop.token_to_col[t] for t in Y]),loop.token_to_col[core.eos_token_id])
                m.update(keys=eventful_keys(receipts),content=C.tolist(),role=R.tolist(),wall_seconds=time.monotonic()-capture_start)
                state["capture"][label]=m;save()
                return X,Y,records,m
            def behavior(label):
                from dataclasses import asdict
                from tools.probes.deep_research.native_mode_generation import evaluate_mode
                cases=behavior_cases(train)
                before=pins();reports={}
                with ExternalEvaluationBackupCache() as cache:
                    for group,items in cases.items():
                        reports[group]=evaluate_mode(core,items,"phase",cache=cache,max_tokens=8,max_seconds=180)
                        if pins()!=before:raise RuntimeError("native behavior evaluation changed owner")
                state.setdefault("behavior",{})[label]=dict(pins=before,reports=reports,exact_owner_restored=True,
                    declared_cases={k:[asdict(c) for c in v] for k,v in cases.items()},heldout_used_for_choice=False)
                save()
            def early_capture(label,seq,prior,full):
                """Experimental actual short-circuit. Full comparator is checked only after each observation."""
                pin=pins()
                pre_receipts={r["key"]:r for r in prior["receipts"]};pre_values={tuple(k):(c,r) for k,c,r in zip(prior["keys"],prior["content"],prior["role"],strict=True)}
                t=lambda x:torch.tensor(x,dtype=torch.float64)
                ordered_pre=[pre_receipts[k] for k in seq];pk=eventful_keys(ordered_pre)
                gate=ReceiptQualifiedSourceStream(ordered_pre,pk,t([pre_values[k][0] for k in pk]),t([pre_values[k][1] for k in pk]),eos_token=core.eos_token_id)
                # Full comparator not accessed until AFTER a real prompt capture and score calculation.
                actual=[];records=[];cvals=[];rvals=[];capture_start=time.monotonic()
                with ExternalEvaluationBackupCache() as cache:
                    for key in seq:
                        if pins()!=pin:raise RuntimeError("before early capture candidate pin drift")
                        x,y,r=capture_sequence(core,mapping[key],ids,cache,query_mode="phase");r["key"]=key
                        if pins()!=pin:raise RuntimeError("after early capture candidate pin drift")
                        X=torch.stack(x) if x else torch.empty((0,loop.d_features),dtype=loop.w_projector.dtype)
                        C,R=full_source_gaps(loop.w_projector,X,torch.tensor([loop.token_to_col[t] for t in y],dtype=torch.long),loop.token_to_col[core.eos_token_id])
                        pos=eventful_keys([r])
                        z=gate.observe(r,pos,C,R)
                        records.append((x,y,r));actual.append(r);cvals.extend(C.tolist());rvals.extend(R.tolist())
                        if z["status"]=="rejected":break
                physical_ticks=sum(r["physical_ticks"] for r in actual)
                if records and any(y for _,y,_ in records):
                    X,Y=training_arrays(records)
                    archive=save_features(out.with_name(f"{out.stem}-{label}.npz"),X,Y,actual,pin["weights"]["projector"])
                else:archive=None
                wall=time.monotonic()-capture_start
                full_receipts={r["key"]:r for r in full["receipts"]}
                full_gaps={tuple(k):(c,r) for k,c,r in zip(full["keys"],full["content"],full["role"],strict=True)}
                exact_r=all(r==full_receipts[r["key"]] for r in actual)
                keys=eventful_keys(actual)
                exact_g=all((c,r)==full_gaps[k] for k,c,r in zip(keys,cvals,rvals,strict=True))
                expected=source_state_admission(prior["keys"],t(prior["content"]),t(prior["role"]),full["keys"],t(full["content"]),t(full["role"]),eos_token=core.eos_token_id)
                z=gate.status()
                state.setdefault("early_capture",{})[label]=dict(order=list(seq),pins=pin,pin_before_after_each=True,receipts=actual,rows=len(keys),keys=keys,
                    content=cvals,role=rvals,archive=archive,capture_ticks=physical_ticks,wall_seconds=wall,gate=z,
                    full_reference_gate_admitted=expected["admitted"],raw_receipts_equal=exact_r,gaps_equal=exact_g,exact_candidate_restored=pins()==pin)
                save()
                if not exact_r or not exact_g or z["admitted"]!=expected["admitted"] or pins()!=pin:
                    raise RuntimeError("early native capture failed full-source parity")
                return z
            with torch.no_grad():
                X,Y,_,_=capture("fit",order)
                anchor=loop.w_projector.detach().clone();nonW=digest(core,omit_W=True)
                W,_,cert=convex_margin_sphere_fit(anchor,X,Y,ids,eos=core.eos_token_id,radius_cap=1.25)
                loop.w_projector.copy_(W)
                if digest(core,omit_W=True)!=nonW:raise RuntimeError("source fit changed nonprojector state")
                state["fit_certificate"]=cert;del X,Y,anchor,W;save()
            _,_,_,pre=capture("pre",order)
            positive=sum(r>0 and (k[2]==core.eos_token_id or c>0) for k,c,r in zip(pre["keys"],pre["content"],pre["role"],strict=True))
            if not positive:
                state["status"]="held_no_positive_source";save();return
            priority=source_priority(order,pre["keys"],pre["content"],pre["role"],eos=core.eos_token_id,policy="weakest")
            state.update(priority_order=priority,priority_pre_only=True,pre_positive_positions=positive);save()
            initial=core.export_runtime_state();initial_pin=pins();initial_sha=data_sha256(initial)
            if behavior_canary:
                if early_stop:raise ValueError("behavior audit must be separate from early-stop execution")
                behavior("pre")
            if early_stop:
                sham=early_capture("early_sham",priority,pre,pre)
                if not sham["admitted"] or not sham["complete_source_inventory"]:raise RuntimeError("sham full source acceptance failed")
            learn(True);tick=core.chemistry.tick
            wave=core.train_wave_with_neuromodulator_reward(pairs,training_modules=["spiking"],query_preparation_mode="phase",mesh_recovery_extra_windows=1)
            elapsed=core.chemistry.tick-tick;learn(False)
            candidate=pins()
            if candidate["source"]!=initial_pin["source"]:raise RuntimeError("candidate source changed")
            state.update(candidate_pins=candidate,candidate_replay_ticks=elapsed,actual_updates=wave["spiking_token_updates"],
                         pair_receipts=wave["pair_training_statuses"],comparisons={});save()
            baseline=None;pred=None
            orders=(("original",order),) if behavior_canary else (("original",order),("weakest",priority),("reverse",tuple(reversed(order))))
            for label,seq in orders:
                _,_,rows,m=capture(label,seq)
                t=lambda x:torch.tensor(x,dtype=torch.float64)
                decision=source_state_admission(pre["keys"],t(pre["content"]),t(pre["role"]),m["keys"],t(m["content"]),t(m["role"]),eos_token=core.eos_token_id)
                # Reindex by declared source key for comparison, never reorder live state during a prompt.
                records={r["key"]:(torch.stack(x) if x else torch.empty((0,loop.d_features)),tuple(y),r) for x,y,r in rows}
                if baseline is None:baseline=records;pred=decision
                exact={k:bool(torch.equal(records[k][0],baseline[k][0]) and records[k][1:]==baseline[k][1:]) for k in order}
                pre_receipts={r["key"]:r for r in pre["receipts"]};pre_values={tuple(k):(c,r) for k,c,r in zip(pre["keys"],pre["content"],pre["role"],strict=True)}
                ordered_pre=[pre_receipts[k] for k in seq]
                pkeys=eventful_keys(ordered_pre)
                gate=ReceiptQualifiedSourceStream(ordered_pre,pkeys,t([pre_values[k][0] for k in pkeys]),t([pre_values[k][1] for k in pkeys]),eos_token=core.eos_token_id)
                post_values={tuple(k):(c,r) for k,c,r in zip(m["keys"],m["content"],m["role"],strict=True)}
                for r in m["receipts"]:
                    ks=eventful_keys([r]);z=gate.observe(r,ks,t([post_values[k][0] for k in ks]),t([post_values[k][1] for k in ks]))
                    if z["status"]=="rejected":break
                state["comparisons"][label]=dict(per_prompt_exact=exact,full_gate=decision,stream_gate=gate.status(),
                    exact_gate_parity=decision["admitted"]==pred["admitted"]==gate.status()["admitted"],
                    candidate_pin_restored=pins()==candidate)
                save()
                if not all(exact.values()) or not state["comparisons"][label]["exact_gate_parity"] or pins()!=candidate:
                    raise RuntimeError("native source order parity failed")
            if behavior_canary:behavior("candidate")
            if crossover_callback is not None:
                if not behavior_canary:raise ValueError("owner crossover requires behavior canary")
                crossover_callback(core=core,initial=initial,candidate=core.export_runtime_state(),
                                   cases=behavior_cases(train),state=state,save=save)
            if lesson_callback is not None:
                if not behavior_canary or early_stop:raise ValueError("lesson comparison requires isolated behavior canary")
                lesson_callback(core=core,initial=initial,candidate=core.export_runtime_state(),train=train,pairs=pairs,
                                capture=capture,behavior=behavior,learn=learn,pins=pins,state=state,save=save)
            if early_stop:
                for label,seq in (("original",order),("weakest",priority)):
                    early_capture("early_"+label,seq,pre,state["capture"][label])
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if pins()!=initial_pin or data_sha256(initial)!=initial_sha:raise RuntimeError("final fitted-owner rollback failed")
            state.update(status="complete",fitted_owner_restored=True,seconds=time.monotonic()-t0);save()
        finally:core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,default=6651)
    p.add_argument("--early-stop",action="store_true");p.add_argument("--fresh-source",action="store_true");p.add_argument("--behavior-canary",action="store_true");a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,early_stop=a.early_stop,fresh_source=a.fresh_source,behavior_canary=a.behavior_canary)
if __name__=="__main__":main()
