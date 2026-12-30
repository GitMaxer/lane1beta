#!/usr/bin/env python3
"""Orange-03 actual disposable Flat native teacher waves and scoped mesh reads."""
from __future__ import annotations
import argparse,json,random,tempfile,shutil,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
import torch.nn.functional as F

from compiler import grounding,dataset,observed
from bpe_input import BPECodec,BPEInputAuthority
from bpe_benchmark import source_core,install_fact,fixture_request
from address import AddressAuthority
from native_flat_scope import NativeScope,InjectedFailure,pin,trace_pin,t_sha,require
from pilot_scope import capture_bank
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.data import TokenizedDialogPair

def summarize_panel(p):
    return dict(writes=p.writes,reads=p.reads,mesh=p.mesh,cleanup=p.cleanup,selected=p.selected,
                source_status=p.qualification.status,address=None if p.qualification.address is None else p.qualification.address.digest)

def fixture(core,assets,seed):
    codec=BPECodec(assets);train,_=dataset();binder=BPEInputAuthority(codec,grounding(),train)
    k=source_core(seed);authority=AddressAuthority(k,input_binding=binder)
    requests=[]
    # Distinct grounded role addresses in the same scene, plus a separate
    # context for the injected-write fault. Actual lesson response copied
    # from the visible authored fact span, NEVER passed to the source gate.
    for i,(g,r,c,ask) in enumerate((("h1","h7","k0","giver"),("h1","h7","k0","receiver"),("h1","h7","k1","giver"))):
        install_fact(k,(g,r,c))
        ob=observed("orange-live-"+str(i),"source-panel",0,0,g,r,c,ask,aliases=(0,0,0,0,0))
        lab=dict(roles=dict(giver=g,receiver=r),context=c,requested_role=ask)
        req=fixture_request(k,ob,lab)
        answer=next(s.literal.decode()for s in ob.slots if s.role==ask)
        ids=core.encode_text(ob.raw.decode());target=core.encode_text(answer)
        require(tuple(ids)==authority.native_ids(req) and authority.qualify(req).status=="observed","fixture source BPE mismatch")
        pair=TokenizedDialogPair("research:orange03_actual",ids,target)
        requests.append((req,pair,answer))
    return binder,k,authority,requests

def run(seed,assets,out):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic()
    report=dict(seed=seed,status="in_progress",release_permitted=False,teacher=[],traversals={},free={})
    def save():out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    save()
    with tempfile.TemporaryDirectory(prefix="orange03-native-")as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for n in ("vocab.json","merges.txt"):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3
            core.apical_feedback_enabled=True;core.use_ngrams=False
            loop=core.spiking_language_loop;ids=tuple(sorted(core._id_to_token_raw));loop.ensure_tokens(ids)
            require(len(ids)==50257,"full BPE vocabulary missing")
            ro=core.dendritic_plateau_readout
            binder,k,authority,requests=fixture(core,assets,seed);scope=NativeScope(core,authority)
            report["inventory"]=[dict(prompt=r.raw.decode(),answer_text=a,source_ids=p.stimulus_ids,response_ids=p.response_ids,
                                  source_proof=authority.qualify(r).proof,input_proof=authority.qualify(r).input_proof)for r,p,a in requests]
            report["initial_tick"]=core.chemistry.tick;report["vocab_count"]=len(ids);save()
            for i,(r,p,a) in enumerate(requests[:2]):
                before=core.chemistry.tick
                with scope.scope(r,writing=True)as panel:
                    wave=core.train_wave_with_neuromodulator_reward([p],wave_idx=i+1,training_modules=["dendritic","spiking"])
                record=summarize_panel(panel)
                record.update(physical_ticks=core.chemistry.tick-before,
                       native_pair_status=wave["pair_training_statuses"],spiking_updates=wave["spiking_token_updates"],
                       dendritic_updates=wave["readout_token_updates"])
                report["teacher"].append(record);save()
                require(len(panel.writes)==1 and panel.writes[0]["trace_status"]=="unique","actual native write/trace missing")
                require(panel.writes[0]["row"]==i and len(scope.entries)==i+1,"distinct native address not retained")
                print("teacher",i,"ticks",record["physical_ticks"],"dendritic",record["dendritic_updates"],"spiking",record["spiking_updates"],flush=True)
            # Failure between *actual live original writer arithmetic* publish
            # and actual native trace registration. Entire Flat is restored.
            anchor=core.export_runtime_state();anchor_sha=data_sha256(anchor);entry_anchor=scope.entries
            bank_before=capture_bank(ro).digest();trace_before=trace_pin(ro);tick_before=core.chemistry.tick
            source_before=data_sha256((dict(k.epochs),tuple(asdict(authority.qualify(r))for r,_,_ in requests),binder.epoch))
            req,pair,_=requests[2];fault_panel=None
            try:
                with scope.scope(req,writing=True,inject_failure=True)as fault_panel:
                    core.train_wave_with_neuromodulator_reward([pair],wave_idx=3,training_modules=["dendritic","spiking"])
            except InjectedFailure:
                altered=dict(bank=capture_bank(ro).digest(),trace=trace_pin(ro),rows=len(ro.w_ca3_attractors),tick=core.chemistry.tick)
                require(len(fault_panel.writes)==1 and altered["bank"]!=bank_before and altered["trace"]==trace_before,
                        "fault did not occur at actual bank/trace boundary")
                core.load_runtime_state(anchor,remove_missing_attributes=True,_transactional=False)
                scope.entries=entry_anchor;ro=core.dendritic_plateau_readout
                restored=pin(core)==anchor_sha
                report["fault"]=dict(panel=summarize_panel(fault_panel),before=dict(bank=bank_before,trace=trace_before,owner=anchor_sha,tick=tick_before),
                                      altered=altered,after=dict(bank=capture_bank(ro).digest(),trace=trace_pin(ro),tick=core.chemistry.tick),exact_owner_restored=restored,
                                      source_before=source_before,source_after=data_sha256((dict(k.epochs),tuple(asdict(authority.qualify(r))for r,_,_ in requests),binder.epoch)))
                save()
                require(restored and capture_bank(ro).digest()==bank_before and trace_pin(ro)==trace_before,"complete fault rollback failed")
            else:raise RuntimeError("expected injected failure missing")
            # No learning during scoped read, but the actual cortical path
            # still executes real ticks. Fixed q/prefix test is explicitly a
            # controlled same-query provenance test, not a learned free answer.
            core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False
            core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            live=core.export_runtime_state();live_sha=data_sha256(live);del anchor
            qA=ro.w_ca3_attractors[0].detach().clone();qB=ro.w_ca3_attractors[1].detach().clone()
            qmid=F.normalize(qA+qB,p=2,dim=0);threshold=float(ro.apical_min_resonance)
            can_shared=float(qmid@qA)>=threshold and float(qmid@qB)>=threshold
            report["controlled"]=dict(actual_qA=t_sha(qA),actual_qB=t_sha(qB),native_q_equal=torch.equal(qA,qB),
                                      actual_q_cos=float(qA@qB),midpoint_q=t_sha(qmid),
                                      midpoint_cosine_to_rows=[float(qmid@qA),float(qmid@qB)],threshold=threshold,
                                      actual_shared_query_feasible=can_shared,prefix=[requests[0][1].response_ids[0]])
            save()
            prefix=report["controlled"]["prefix"]
            def read_step(r,q):
                with scope.scope(r)as panel:
                    scope.select_explicit(panel,q)
                    t0=core.chemistry.tick
                    components,cortical_out,_,vocab=core._language_token_components(
                        q,prefix,1,syntax_context=torch.zeros_like(q),syntax_state={},cortical_learning=False,
                        hippocampal_learning=False,episodic_votes={},tdr_context_scores={},use_tdr_context=False,
                        include_auxiliary_heads=False,output_token_ids=list(ids))
                    logits=components["mesh_decoder"]
                    require(tuple(vocab)==ids and len(logits)==50257,"native full vocabulary mismatch")
                    row=summarize_panel(panel);row.update(physical_ticks=core.chemistry.tick-t0,score_sha=t_sha(logits),
                           actual_eventful=bool(core.spiking_language_loop.last_spike_nonzero),winner=int(vocab[int(logits.argmax())]))
                    return row
            def restore(state,sha):
                core.load_runtime_state(state,remove_missing_attributes=True,_transactional=False)
                require(pin(core)==sha,"read-only anchor rollback failed")
            def verify_read(row,idx):
                require(row["mesh"][0]["ca3_row"]==idx and row["mesh"][0]["ca3_cue_available"],"wrong actual scoped mesh row")
                expected_trace=core.dendritic_plateau_readout.episode_trace(idx)
                require(row["reads"][0]["ctx"]["trace"]==expected_trace and row["reads"][0]["cue_sha"]==t_sha(core.get_vec64(expected_trace[0])),
                        "actual apical cue source mismatch")
            # Actual learned pole geometry, no equal-query coercion. Each
            # source uses its originally acquired query, with genuine mesh
            # execution; separate from fixed-q cache stress below.
            report["acquired_traversal"]=[]
            for idx in (0,1,0):
                result=read_step(requests[idx][0],(qA,qB)[idx]);verify_read(result,idx)
                report["acquired_traversal"].append(result);save()
            restore(live,live_sha)
            # Actual naturally prepared full-vocabulary free response (small
            # cap) for each trained panel. This measures, not forces, behavior.
            for idx,(req,pair,answer) in enumerate(requests[:2]):
                before=core.chemistry.tick
                with scope.scope(req)as panel:
                    result=core.pure_neural_generate_response(req.raw.decode(),max_tokens=4,use_ngrams=False,
                         beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True)
                # Retain exact native return fields, avoiding opaque runtime
                # object serialization. Raw decisions may be recorded elsewhere.
                record=summarize_panel(panel);record.update(physical_ticks=core.chemistry.tick-before,
                       result={key:value for key,value in result.items() if isinstance(value,(str,int,float,bool,type(None)))},
                       expected_answer=answer)
                report["free"][str(idx)]=record;save()
                restore(live,live_sha)
            # The true acquired q geometry may not have a common query above the
            # original threshold (Cauchy-Schw midpoint bound). Never lower it.
            # Explicitly controlled equal-pole copy is separate, preserving
            # actual acquired traces; exact original owner restored at end.
            ro=core.dendritic_plateau_readout
            if can_shared:
                q=qmid;report["controlled"]["intervention"]="none_shared_native_geometry"
            else:
                q=qA.clone();old_trace=trace_pin(ro)
                old_sdr=t_sha(ro.w_ca3_sdr);old_sal=t_sha(ro.w_ca3_salience)
                with torch.no_grad():ro.w_ca3_attractors[1].copy_(qA)
                require(trace_pin(ro)==old_trace and t_sha(ro.w_ca3_sdr)==old_sdr and t_sha(ro.w_ca3_salience)==old_sal,
                        "controlled geometry intervention changed unrelated data")
                report["controlled"]["intervention"]="controlled_copy_A_pole_vector_to_B_for_equal_query_cache_test_only"
            report["controlled"]["controlled_q"]=t_sha(q);report["controlled"]["controlled_equal_poles"]=torch.equal(ro.w_ca3_attractors[0],ro.w_ca3_attractors[1]);save()
            cache_anchor=core.export_runtime_state();cache_sha=data_sha256(cache_anchor)
            for name,order in (("ABA",(0,1,0)),("BAB",(1,0,1))):
                rows=[]
                for idx in order:
                    row=read_step(requests[idx][0],q);verify_read(row,idx);rows.append(row)
                    report["traversals"][name]=rows;save()
                require(len({x["reads"][0]["query_sha"]for x in rows})==1,"cache challenge actual syntax query not identical")
                restore(cache_anchor,cache_sha);print(name,"exact cache traversal",flush=True)
            ro=core.dendritic_plateau_readout
            syntax_q=F.normalize(q,p=2,dim=0)
            old=core._language_apical_context(syntax_q);report["legacy_q_cache"]=dict(row=old["pole_idx"],trace=old["trace"],query_sha=t_sha(syntax_q))
            warm=read_step(requests[0][0],q);r=requests[0][0];bank0=capture_bank(ro).digest();trace0=trace_pin(ro)
            require(warm["reads"][0]["query_sha"]==report["legacy_q_cache"]["query_sha"],"legacy cache key differs from actual scoped syntax query")
            binder.revoke_cue(r.scope,r.query_id,r.spans[0].cue.witnesses[0][0])
            closed=read_step(r,q);other=read_step(requests[1][0],q)
            # Outside the scoped route the original q-only cache behavior is
            # still exactly legacy; no global policy changes.
            legacy_after=core._language_apical_context(syntax_q)
            report["revocation"]=dict(warm=warm,revoked=closed,other=other,
                bank_unchanged=capture_bank(ro).digest()==bank0,trace_unchanged=trace_pin(ro)==trace0,
                unscoped_legacy_unchanged=old==legacy_after)
            save()
            require(closed["mesh"][0]["ca3_cue_available"] is False and closed["mesh"][0]["ca3_row"] is None
                    and other["mesh"][0]["ca3_row"]==1 and other["mesh"][0]["ca3_cue_available"]
                    and report["revocation"]["bank_unchanged"]and report["revocation"]["trace_unchanged"],"source-only revocation leaked native cue")
            restore(live,live_sha)
            report.update(status="complete",owner_restored=True,seconds=time.monotonic()-start);save()
        finally:core.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,default=7301);a=p.parse_args()
    torch.set_num_threads(1);run(a.seed,a.assets,a.out)
