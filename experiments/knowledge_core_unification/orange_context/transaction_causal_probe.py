#!/usr/bin/env python3
"""Orange-04 actual transaction contract and frozen-owner causal CA3 ablation."""
from __future__ import annotations
import argparse,json,random,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch

from native_flat_probe import fixture,summarize_panel
from native_flat_scope import NativeScope,require,pin,t_sha
from native_transaction import execute,state_receipt
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

def render(t):
    out={k:v for k,v in t.items() if k not in ("panel","wave")}
    if t.get("panel") is not None:out["panel"]=summarize_panel(t["panel"])
    if t.get("wave") is not None:
        w=t["wave"];out["native_wave"]=dict(credit=w["pair_training_statuses"],spiking=w["spiking_token_updates"],dendritic=w["readout_token_updates"])
    return out

def run(seed,assets,out):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic()
    report=dict(seed=seed,status="in_progress",release_permitted=False,teacher=[],faults=[],causal=[])
    def save():out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    save()
    with tempfile.TemporaryDirectory(prefix="orange04-native-")as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for n in ("vocab.json","merges.txt"):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3
            core.apical_feedback_enabled=True;core.use_ngrams=False
            loop=core.spiking_language_loop;ids=tuple(sorted(core._id_to_token_raw));loop.ensure_tokens(ids)
            require(len(ids)==50257,"full BPE vocabulary")
            binder,k,authority,requests=fixture(core,assets,seed);scope=NativeScope(core,authority)
            report["inventory"]=[dict(prompt=r.raw.decode(),answer=a,source_ids=p.stimulus_ids,response_ids=p.response_ids)for r,p,a in requests];save()
            # Mismatched original source IDs must refuse before any tick.
            before=state_receipt(core);refused=execute(scope,requests[0][0],requests[1][1])
            require(refused["status"]=="refused_before_ticks" and state_receipt(core)==before,"mismatched source mutated owner")
            report["mismatched_source_refused"]=True;save()
            for i,(r,p,a) in enumerate(requests[:2]):
                result=execute(scope,r,p,wave_idx=i+1);report["teacher"].append(render(result));save()
                require(result["status"]=="committed" and result["panel"].writes[0]["row"]==i,"transaction teacher failed")
                print(seed,"teacher",i,result["after"]["ticks"]-result["before"]["ticks"],flush=True)
            forms=("before_trace","after_trace")if seed==7401 else ("after_wave",)
            for fault in forms:
                r,p,_=requests[2];result=execute(scope,r,p,wave_idx=3,fault=fault)
                report["faults"].append(dict(fault=fault,**render(result)));save()
                require(result["status"]=="rolled_back" and result["reason"]=="InjectedFailure" and result["before"]==result["after"]
                        and result["source_before"]==result["source_after"],"fault transaction failed")
                require(result["altered"]["bank"]!=result["before"]["bank"],"no actual bank write before fault")
                if fault=="before_trace":require(result["altered"]["trace"]==result["before"]["trace"],"fault was not before trace")
                else:require(result["altered"]["trace"]!=result["before"]["trace"],"actual trace write missing")
                print(seed,fault,"exact full rollback",flush=True)
            core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
            core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            anchor=core.export_runtime_state();root_sha=data_sha256(anchor)
            bank=core.dendritic_plateau_readout
            qvec=[bank.w_ca3_attractors[i].detach().clone()for i in (0,1)]
            for row,(req,pair,answer) in enumerate(requests[:2]):
                for pos in (0,1):
                    prefix=pair.response_ids[:pos];arms={};vectors={}
                    for arm in ("native_trace","ca3_ablated","native_repeat"):
                        core.load_runtime_state(anchor,remove_missing_attributes=True,_transactional=False)
                        require(pin(core)==root_sha,"fixed owner anchor mismatch")
                        q=qvec[row]
                        with scope.scope(req)as panel:
                            scope.select_explicit(panel,q)
                            t0=core.chemistry.tick
                            components,physical,_,vocab=core._language_token_components(
                                q,prefix,pos,syntax_context=torch.zeros_like(q),syntax_state={},cortical_learning=False,
                                hippocampal_learning=False,episodic_votes={},tdr_context_scores={},use_tdr_context=False,
                                include_auxiliary_heads=False,output_token_ids=list(ids),ablation={"ca3":True} if arm=="ca3_ablated"else None)
                            require(tuple(vocab)==ids,"full vocab mismatch")
                            logits=components["mesh_decoder"].detach().clone()
                            feature=core.spiking_language_loop.decoder_input(core.spiking_language_loop.last_features).detach().clone()
                            inputv=physical.presented_input.detach().clone()
                            vectors[arm]=(inputv,feature,logits)
                            rec=summarize_panel(panel);rec.update(physical_ticks=core.chemistry.tick-t0,
                                    feature=feature.cpu().tolist(),feature_sha=t_sha(feature),score_sha=t_sha(logits),
                                    input_sha=t_sha(inputv),eventful=bool(core.spiking_language_loop.last_spike_nonzero),
                                    highest=int(ids[int(logits.argmax())]),eos_margin=float(logits[-1]-logits[:-1].max()))
                            arms[arm]=rec
                    a,b,c=(vectors[n]for n in ("native_trace","ca3_ablated","native_repeat"))
                    exact=[torch.equal(x,z)for x,z in zip(a,c,strict=True)]
                    distances=dict(input_l2=float((a[0]-b[0]).double().norm()),feature_l2=float((a[1]-b[1]).double().norm()),
                                   score_max_abs=float((a[2]-b[2]).abs().max()),score_l2=float((a[2]-b[2]).double().norm()))
                    require(all(exact),"fixed owner repeat not exact")
                    require(arms["native_trace"]["mesh"][0]["ca3_row"]==row and arms["native_trace"]["mesh"][0]["ca3_cue_available"],"qualified trace absent")
                    require(arms["ca3_ablated"]["mesh"][0]["ca3_trace_status"]=="ablated"and not arms["ca3_ablated"]["mesh"][0]["ca3_cue_available"],"trace ablation mismatch")
                    report["causal"].append(dict(row=row,position=pos,arms=arms,exact_repeated=exact,distances=distances));save()
                    print(seed,row,pos,distances,flush=True)
            core.load_runtime_state(anchor,remove_missing_attributes=True,_transactional=False)
            require(pin(core)==root_sha,"final exact owner restore")
            report.update(status="complete",anchor_restored=True,seconds=time.monotonic()-start);save()
        finally:core.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,required=True);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out)
