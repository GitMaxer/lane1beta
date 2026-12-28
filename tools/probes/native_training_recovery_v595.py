#!/usr/bin/env python3
"""Matched stock teacher-time recovery: actual content versus EOS event coverage."""
from __future__ import annotations
import argparse,json,random,shutil,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
from tools.probes.native_language_source_v591 import facts,generation_cases,OLD,NEW,STABLE,snapshot,sha_file
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import observe_source_fact
from tools.probes.deep_research.native_teacher_credit_balance import summarize_teacher_credit

def run(seed,training_recovery,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    t0=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="v595-teacher-recovery-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for name in ("vocab.json","merges.txt"):shutil.copyfile(assets/name,target/name)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            # Stock training recovery requires complete temporal windows.
            # Both matched arms use the same explicit fresh-owner config;
            # default-window pilot is a separate architecture control.
            core.life.cfg.language_full_window=True
            core.life.cfg.ticks_per_token=3
            vocab=sorted(core._id_to_token_raw);core.spiking_language_loop.ensure_tokens(vocab);assert len(vocab)==50257
            h=core.life.hippo.episodic;d=h.vsa_dht
            w=VersionedExactDHT(d,scope=data_sha256(("IUPAC V595",seed,training_recovery)),quiescent=True)
            j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True)
            old,new=facts();heads={};observations=[];evals={}
            def evaluate(phase,mapping):
                before=snapshot(h,d);writer_tick=core.chemistry.tick
                py=random.getstate();np_rng=np.random.get_state();torch_rng=torch.get_rng_state().clone()
                exported=core.export_runtime_state();pin=data_sha256(exported);evaluator=None;out={}
                try:
                    evaluator=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
                        cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
                    evaluator.load_runtime_state(exported,remove_missing_attributes=True)
                    assert data_sha256(evaluator.export_runtime_state(reuse_tensors=True,versions={}))==pin
                    for name,extra,release in (("default",0,False),("combined",1,True)):
                        r=run_native_generation_probe(evaluator,generation_cases(mapping),max_tokens=4,
                                  max_physical_ticks=1000,max_seconds=180.,
                                  mesh_recovery_extra_windows=extra,release_adaptation=release)
                        assert data_sha256(evaluator.export_runtime_state(reuse_tensors=True,versions={}))==pin
                        out[name]=r
                finally:
                    if evaluator is not None:evaluator.close()
                    random.setstate(py);np.random.set_state(np_rng);torch.set_rng_state(torch_rng)
                    del exported
                assert core.chemistry.tick==writer_tick and snapshot(h,d)==before and w.current(d,w.revision)
                evals[phase]=dict(pinned_runtime_sha256=pin,arms=out)
            for phase,batch in (("old",old),("revision",new)):
                for f in batch:
                    o=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,
                        previous=heads.get(f.key),modules=("hippocampus","spiking"),recovery_windows=training_recovery,disposable=True)
                    r=o["row"];heads[f.key]=r.version_sha256
                    targets=tuple(core.encode_text(f.answer))+(core.eos_token_id,)
                    balance=summarize_teacher_credit(o["train_report"],targets,core.eos_token_id,declared_windows=training_recovery)
                    observations.append(dict(phase=phase,key=f.key,version=r.version_sha256,
                        actual_physical_ticks=o["physical_ticks"],source_target_ids=targets,
                        balance=balance,actual_terminal_tick=o["terminal_tick"]))
                evaluate(phase,{**(OLD if phase=="old" else NEW),**STABLE})
            return dict(seed=seed,declared_training_recovery=training_recovery,vocab_count=len(vocab),
                        observations=observations,training_ticks=sum(o["actual_physical_ticks"] for o in observations),
                        actual_updates=sum(o["balance"]["updates"] for o in observations),
                        actual_extra_windows=sum(o["balance"]["actual_extra_windows"] for o in observations),
                        actual_recovered_tokens=sum(o["balance"]["actual_recovered_tokens"] for o in observations),
                        free_generation=evals,writer_preserved=True,language_full_window=True,ticks_per_token=3,seconds=time.monotonic()-t0,release_permitted=False)
        finally:core.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[5951,5953]);p.add_argument("--training-arms",type=int,nargs="+",choices=(0,1),default=[0,1])
    a=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in a.seeds:
        for arm in a.training_arms:
            r=run(seed,arm,a.assets);out.append(r)
            a.out.write_text(json.dumps(dict(asset_sha256={n:sha_file(a.assets/n) for n in ("vocab.json","merges.txt")},
                planned_panels=len(a.seeds)*len(a.training_arms),completed_panels=len(out),panels=out,release_permitted=False),indent=2)+"\n")
            print(seed,arm,r["training_ticks"],r["actual_updates"],r["actual_extra_windows"],r["actual_recovered_tokens"],
                  [(phase,[(name,x["completed_correct"],x["empty"],x["learned_eos"]) for name,x in v["arms"].items()]) for phase,v in r["free_generation"].items()],flush=True)
if __name__=="__main__":main()
