#!/usr/bin/env python3
"""Matched actual source learning with label-free input query transport."""
from __future__ import annotations
import argparse,json,random,shutil,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_margin_geometry_v597 import inventory,save_features
from tools.probes.native_language_source_v591 import NEW,STABLE
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import observe_source_fact
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.native_full_vocab_retention import digest,check_vocab,training_arrays,sphere_competitor_fit,raw_train_joint_margins
from tools.probes.deep_research.native_balanced_margin import feature_geometry,balanced_margin_sphere_fit,exact_collision_ceiling
from tools.probes.deep_research.native_mode_generation import evaluate_mode

def heldouts():
    return tuple(GenerationCase(f"{n}-reserve-{i}",f"reserve-{i}",p,(v,)) for n,v in sorted({**NEW,**STABLE}.items())
             for i,p in enumerate((f"Identify the official element symbol for atomic number {n}.",
                                  f"Give the chemical symbol assigned to atomic number {n}.")))

def run(seed,assets,out,mode,*,fit_arms=("sphere_joint_margin","balanced_full_margin"),held_fn=heldouts,infer_modes=("native","consistent"),extra_fit=None,configure=None,capture_mode="consistent",fit_factory=None,evaluation_adaptor=None,fit_infer_modes=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    t0=time.monotonic();state=dict(seed=seed,training_query_mode=mode,release_permitted=False,status="in_progress")
    def save():out.write_text(json.dumps(state,indent=2)+"\n")
    with tempfile.TemporaryDirectory(prefix="v600-mode-learning-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for n in ("vocab.json","merges.txt"):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3
            ids=tuple(sorted(core._id_to_token_raw));core.spiking_language_loop.ensure_tokens(ids);assert len(ids)==50257
            old,new,train,_=inventory();held=held_fn()
            if configure is not None:state["sensory_calibration"]=configure(core,train)
            assert not {tuple(core.encode_text(f.prompt)) for _,f in train}&{tuple(core.encode_text(c.prompt)) for c in held}
            state.update(preregistered_train=[dict(key=k,prompt=f.prompt,source_record_sha=f.digest()) for k,f in train],
                         preregistered_heldout=[dict(case_id=c.case_id,prompt=c.prompt,accepted=c.accepted) for c in held],
                         vocab_count=len(ids),initial_runtime_sha=digest(core));save()
            h=core.life.hippo.episodic;d=h.vsa_dht
            w=VersionedExactDHT(d,scope=data_sha256(("IUPAC V600",seed)),quiescent=True)
            j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True)
            heads={};obs=[]
            for f in old+new:
                o=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,
                    previous=heads.get(f.key),modules=("hippocampus","spiking"),query_mode=mode,disposable=True)
                r=o["row"];heads[f.key]=r.version_sha256
                obs.append(dict(key=f.key,version=r.version_sha256,physical_ticks=o["physical_ticks"],
                                actual_updates=o["train_report"]["spiking_token_updates"],query_mode=o["declared_training_query_mode"]))
            w.close(d,expected_revision=w.revision)
            state.update(source_observations=obs,training_ticks=sum(o["physical_ticks"] for o in obs));save()
            loop=core.spiking_language_loop
            core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False
            core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            check_vocab(core,ids)
            nonW=digest(core,omit_W=True);anchor=loop.w_projector.detach().clone();initial=digest(core)
            state["arms"]={};state["fit"]={}
            def evaluate(infer,cache):
                return (evaluation_adaptor(core,held,infer,cache) if evaluation_adaptor is not None
                        else evaluate_mode(core,held,infer,cache=cache))
            with ExternalEvaluationBackupCache() as cache:
                for infer in infer_modes:
                    state["arms"]["stock_"+infer]=evaluate(infer,cache)
                    assert digest(core)==initial
                    save()
                if fit_factory is not None:
                    extra_fit,state["protected_capture"]=fit_factory(core,ids,cache,out)
                    assert digest(core)==initial
                    save()
                receipts=[]
                for k,f in train:
                    xs,ys,r=capture_sequence(core,f,ids,cache,query_mode=capture_mode)
                    r["key"]=k;receipts.append((xs,ys,r));assert digest(core)==initial
                state.update(capture_receipts=[r[2] for r in receipts],capture_ticks=sum(r[2]["physical_ticks"] for r in receipts));save()
                x,y=training_arrays(receipts)
                state["collision_ceiling"]=exact_collision_ceiling(x,y)
                state["feature_geometry"]=feature_geometry(anchor,x,y,ids,core.eos_token_id)
                state["archive"]=save_features(out.with_name(out.stem+"-features.npz"),x,y,[r[2] for r in receipts],data_sha256(anchor));save()
                for arm in fit_arms:
                    if arm=="sphere_joint_margin":candidate,_,detail=sphere_competitor_fit(anchor,x,y,ids,ridge=.1,max_iter=48,eos_id=core.eos_token_id,joint_margin=.1)
                    elif arm=="balanced_full_margin":candidate,_,detail=balanced_margin_sphere_fit(anchor,x,y,ids,eos=core.eos_token_id,max_iter=48,margin=.1,tau=.1,ridge=.05)
                    elif extra_fit is not None:candidate,_,detail=extra_fit(arm,anchor,x,y,ids,core.eos_token_id)
                    else:raise ValueError("unapproved fit arm")
                    detail["training_raw_margins"]=raw_train_joint_margins(candidate,x,y,ids,core.eos_token_id)
                    with torch.no_grad():loop.w_projector.copy_(candidate)
                    assert digest(core,omit_W=True)==nonW
                    owner=digest(core)
                    for infer in fit_infer_modes or (capture_mode,):
                        state["arms"][arm+"_"+infer]=evaluate(infer,cache)
                        assert digest(core)==owner and digest(core,omit_W=True)==nonW
                    state["fit"][arm]=detail;save()
                    with torch.no_grad():loop.w_projector.copy_(anchor)
                    assert digest(core)==initial
            state.update(status="complete",anchor_restored=True,nonW_unchanged=True,seconds=time.monotonic()-t0);save()
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6001]);p.add_argument("--modes",nargs="+",default=["native","consistent"],choices=["native","consistent"])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for mode in a.modes:
            path=a.out/f"seed-{seed}-{mode}.json";run(seed,a.assets,path,mode)
            r=json.loads(path.read_text());print(seed,mode,r["status"],[(k,v["completed_correct"],v["empty"]) for k,v in r["arms"].items()],flush=True)
if __name__=="__main__":main()
