#!/usr/bin/env python3
"""Matched full-BPE stock physical recovery x fast adaptation release after IUPAC source revisions."""
from __future__ import annotations
import argparse,json,random,shutil,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_language_source_v591 import facts,generation_cases,NEW,STABLE,snapshot,sha_file
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import observe_source_fact
from tools.probes.deep_research.native_recovery_factorial import run_factorial


def run(seed,assets,offset):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    t0=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="v593-iupac-recovery-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for name in ("vocab.json","merges.txt"):shutil.copyfile(assets/name,target/name)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            vocab=sorted(core._id_to_token_raw);core.spiking_language_loop.ensure_tokens(vocab);assert len(vocab)==50257
            h=core.life.hippo.episodic;d=h.vsa_dht
            w=VersionedExactDHT(d,scope=data_sha256(("IUPAC V593",seed)),quiescent=True)
            j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True)
            old,new=facts();heads={};observations=[]
            for phase,batch in (("old",old),("revision",new)):
                for f in batch:
                    o=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,
                                          previous=heads.get(f.key),modules=("hippocampus","spiking"),disposable=True)
                    r=o["row"];heads[f.key]=r.version_sha256
                    observations.append(dict(phase=phase,key=f.key,version=r.version_sha256,
                             physical_ticks=o["physical_ticks"],spiking_updates=o["train_report"]["spiking_token_updates"]))
            assert tuple(sorted(core.spiking_language_loop.token_ids))==tuple(vocab)
            before=snapshot(h,d);writer_tick=core.chemistry.tick
            py=random.getstate();np_rng=np.random.get_state();torch_rng=torch.get_rng_state().clone()
            exported=core.export_runtime_state();pin=data_sha256(exported);evaluator=None
            try:
                evaluator=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
                    cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
                evaluator.load_runtime_state(exported,remove_missing_attributes=True)
                result=run_factorial(evaluator,generation_cases({**NEW,**STABLE}),expected_runtime_sha256=pin,
                                   order_offset=offset,disposable=True,max_tokens=4)
            finally:
                if evaluator is not None:evaluator.close()
                random.setstate(py);np.random.set_state(np_rng);torch.set_rng_state(torch_rng)
                del exported
            assert core.chemistry.tick==writer_tick and snapshot(h,d)==before and w.current(d,w.revision)
            return dict(seed=seed,source_observations=observations,training_ticks=sum(o["physical_ticks"] for o in observations),
                        actual_spiking_updates=sum(o["spiking_updates"] for o in observations),vocab_count=len(vocab),
                        writer_preserved=True,evaluator_runtime_sha256=pin,factorial=result,
                        seconds=time.monotonic()-t0,release_permitted=False)
        finally:core.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[5911,5913,5917]);a=p.parse_args();torch.set_num_threads(1)
    panels=[]
    for seed in a.seeds:
        offset={5911:0,5913:1,5917:2}.get(seed,seed%4)
        r=run(seed,a.assets,offset);panels.append(r)
        a.out.write_text(json.dumps(dict(asset_sha256={n:sha_file(a.assets/n) for n in ("vocab.json","merges.txt")},
            planned_panels=len(a.seeds),completed_panels=len(panels),panels=panels,release_permitted=False),indent=2)+"\n")
        print(seed,r["training_ticks"],r["actual_spiking_updates"],
              [(name,o["report"].get("case_count"),o["report"].get("empty"),o["report"].get("learned_eos"),
                o["report"].get("completed_correct"),o["report"].get("physical_ticks"),o["report"].get("error"))
               for name,o in r["factorial"]["arms"].items()],flush=True)
if __name__=="__main__":main()
