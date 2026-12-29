#!/usr/bin/env python3
"""Actual IUPAC multi-BPE teacher capture, frozen-competitor source-sphere fit."""
from __future__ import annotations
import argparse,json,random,shutil,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
from tools.probes.native_language_source_v591 import facts,generation_cases,NEW,STABLE,sha_file
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import observe_source_fact
from tools.probes.native_full_vocab_retention import (
    first_prefill,generation,observe_windows,verify_window_receipt,rank_metrics,digest,
    check_vocab,training_arrays,sphere_competitor_fit,raw_train_joint_margins,
)

@torch.no_grad()
def capture_sequence(core,fact,ids,cache,*,query_mode="native",recovery_windows=1,max_teacher_positions=5):
    """Reuse exact underlying V596 predecessor receipt logic for true sequences."""
    if type(recovery_windows) is not int or not 0<=recovery_windows<=16:raise ValueError("invalid bounded teacher recovery")
    expected=tuple(core.encode_text(fact.answer))+(core.eos_token_id,)
    if type(max_teacher_positions) is not int or not 2<=max_teacher_positions<=8 or not 2<=len(expected)<=max_teacher_positions or core.eos_token_id in expected[:-1]:
        raise ValueError("actual training source sequence boundary")
    start=int(core.chemistry.tick);features=[];labels=[];metrics=[]
    with core.evaluation_context(external_backup_cache=cache):
        with first_prefill(core) as prefill:
            if query_mode=="native":result=generation(core,fact.prompt,recovery=recovery_windows,release=True,max_tokens=1)
            elif query_mode in ("consistent","phase"):result=core.pure_neural_generate_response(fact.prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=recovery_windows,release_adaptation=True,query_preparation_mode=query_mode)
            else:raise ValueError("unapproved query mode")
        scout_ticks=int(core.chemistry.tick)-start
        if len(prefill)!=1 or result.get("generation_route")!="beam_decoder" or result.get("main_beam_entered") is not True:
            raise RuntimeError("actual native prefill missing")
        q,snap,pin,read,event=prefill[0]
        if data_sha256({"q":q,"snapshot":snap})!=pin:raise RuntimeError("prefill snapshot changed")
        core.load_runtime_state(snap,remove_missing_attributes=True)
        if not torch.equal(torch.get_rng_state(),snap["rng"]["torch"]):raise RuntimeError("prefill RNG mismatch")
        for pos,target in enumerate(expected):
            before=int(core.chemistry.tick)
            with observe_windows(core) as windows:
                tokens,logits,out,_=core._language_token_distribution(q,list(expected[:pos]),pos,use_tdr=True,
                                      capture_channel_norms=True,mesh_recovery_extra_windows=recovery_windows)
            loop=core.spiking_language_loop;end=int(core.chemistry.tick)
            frames,physical=verify_window_receipt(core,out,windows,before,end,recovery_windows)
            if tokens!=list(ids) or not frames:raise RuntimeError("teacher full vocabulary/physical frame mismatch")
            has_event=loop.last_spike_nonzero
            x=loop.decoder_input(loop.last_features).detach().cpu().clone()
            if pos==0 and (not torch.equal(x,read) or has_event!=event):raise RuntimeError("teacher first event differs from target-blind scout")
            m=rank_metrics(logits,tokens,target,eventful=has_event,eos=core.eos_token_id)
            m.update(position=pos,frame_ticks=frames,physical_frame_ticks=physical,observed_windows=windows,feature_sha256=data_sha256(x))
            if has_event:
                direct=(x.to(loop.w_projector)@loop.w_projector).to(logits)
                if not torch.allclose(direct,logits,atol=2e-6,rtol=2e-6):raise RuntimeError("native linear readout mismatch")
                if x.ndim!=1 or not bool(torch.isfinite(x).all()) or not bool(x.norm()):raise RuntimeError("invalid physical source feature")
                m["native_linear_max_abs_error"]=float((direct-logits).abs().max())
                features.append(x);labels.append(target)
            metrics.append(m)
        end=int(core.chemistry.tick)
    if core.chemistry.tick!=start:raise RuntimeError("capture clock failed rollback")
    return features,labels,dict(key=":".join(fact.key),family=fact.key[0],split="train",source_record_sha256=fact.digest(),
                   query_mode=query_mode,prefill_sha256=pin,physical_ticks=end-start+scout_ticks,teacher_path_ticks=end-start,scout_discarded_ticks=scout_ticks,
                   expected_ids=expected,positions=metrics)

def run(seed,assets,out):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    t0=time.monotonic();state=dict(seed=seed,release_permitted=False,status="in_progress")
    def save():out.write_text(json.dumps(state,indent=2)+"\n")
    with tempfile.TemporaryDirectory(prefix="v596-source-margin-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for name in ("vocab.json","merges.txt"):shutil.copyfile(assets/name,target/name)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3
            ids=tuple(sorted(core._id_to_token_raw));core.spiking_language_loop.ensure_tokens(ids);assert len(ids)==50257
            h=core.life.hippo.episodic;d=h.vsa_dht
            w=VersionedExactDHT(d,scope=data_sha256(("IUPAC V596",seed)),quiescent=True)
            j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True)
            old,new=facts();heads={};obs=[]
            for f in old+new:
                o=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,
                    previous=heads.get(f.key),modules=("hippocampus","spiking"),disposable=True)
                r=o["row"];heads[f.key]=r.version_sha256
                obs.append(dict(key=f.key,version=r.version_sha256,physical_ticks=o["physical_ticks"],
                                actual_updates=o["train_report"]["spiking_token_updates"]))
            w.close(d,expected_revision=w.revision)
            state.update(source_observations=obs,training_ticks=sum(x["physical_ticks"] for x in obs),
                         vocab_count=len(ids),vocab_sha256=data_sha256(ids));save()
            loop=core.spiking_language_loop
            core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False
            core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            check_vocab(core,ids)
            nonW=digest(core,omit_W=True);anchor=loop.w_projector.detach().clone();initial=digest(core)
            # Current dated values plus stable controls; only training prompts.
            current=tuple(new)+tuple(f for f in old if int(f.key[0]) in STABLE)
            receipts=[]
            with ExternalEvaluationBackupCache() as cache:
                for f in current:
                    receipts.append(capture_sequence(core,f,ids,cache))
                    assert digest(core)==initial
            state.update(capture_receipts=[r[2] for r in receipts],same_owner_capture_rollback=True,
                         capture_ticks=sum(r[2]["physical_ticks"] for r in receipts));save()
            x,y=training_arrays(receipts);content=sum(t!=core.eos_token_id for t in y);eos=len(y)-content
            state.update(captured_content_events=content,captured_eos_events=eos)
            if not content or not eos:
                state["status"]="held_no_content_or_eos_event_support";save();return
            evals={};details={}
            for arm,margin in (("stock",None),("sphere_ce",None),("sphere_joint_margin",.1)):
                if arm=="stock":candidate=anchor;detail={}
                else:
                    candidate,active,detail=sphere_competitor_fit(anchor,x,y,ids,ridge=.1,max_iter=12,eos_id=core.eos_token_id,joint_margin=margin)
                    detail["supported_token_ids"]=active
                detail["training_raw_margins"]=raw_train_joint_margins(candidate,x,y,ids,core.eos_token_id)
                with torch.no_grad():loop.w_projector.copy_(candidate)
                assert digest(core,omit_W=True)==nonW
                owner=digest(core)
                r=run_native_generation_probe(core,generation_cases({**NEW,**STABLE}),max_tokens=4,
                                  mesh_recovery_extra_windows=1,release_adaptation=True,max_physical_ticks=1500,max_seconds=180.)
                assert digest(core)==owner and digest(core,omit_W=True)==nonW
                evals[arm]=r;details[arm]=detail;state.update(arms=evals,fit=details);save()
                del candidate
            with torch.no_grad():loop.w_projector.copy_(anchor)
            assert digest(core)==initial
            state.update(status="complete",anchor_restored=True,nonW_unchanged=True,seconds=time.monotonic()-t0);save()
        finally:core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,default=5961)
    a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out)
if __name__=="__main__":main()
