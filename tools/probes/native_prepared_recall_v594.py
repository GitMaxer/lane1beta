#!/usr/bin/env python3
"""V594 matched actual native prefill physical recall capture, IUPAC source revision."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_language_source_v591 import facts,OLD,NEW,STABLE,OLD_VALID,NEW_VALID
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import observe_source_fact
from tools.probes.deep_research.native_prepared_recall_receipt import preview_prepared_recall

def run(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v594-iupac-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for name in ("vocab.json","merges.txt"):shutil.copyfile(assets/name,target/name)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            vocab=sorted(core._id_to_token_raw);core.spiking_language_loop.ensure_tokens(vocab)
            assert len(vocab)==50257
            h=core.life.hippo.episodic;d=h.vsa_dht
            w=VersionedExactDHT(d,scope=data_sha256(("IUPAC V594",seed)),quiescent=True)
            j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True)
            old,new=facts();heads={};observations=[];queries=[]
            for phase,batch,at in (("old",old,OLD_VALID),("revision",new,NEW_VALID)):
                for f in batch:
                    r=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,
                                          previous=heads.get(f.key),modules=("hippocampus","spiking"),disposable=True)
                    row=r["row"];heads[f.key]=row.version_sha256
                    observations.append(dict(phase=phase,key=f.key,version=row.version_sha256,
                         eid=row.claim.native_episode_id,physical_ticks=r["physical_ticks"],
                         actual_updates=r["train_report"]["spiking_token_updates"]))
                # Two query phrasings; source key is caller metadata, not
                # answer or natural-language key parser. Actual prefill ticks
                # run in order, not reset; paired raw retained votes share
                # exactly the same physical observation.
                for n in sorted((*OLD,*STABLE)):
                    for kind,prompt in (("heldout",f"Give the symbol of atomic number {n}."),
                                         ("seen",f"What is the chemical symbol for element {n}?")):
                        k=(str(n),"chemical-symbol","IUPAC")
                        x=preview_prepared_recall(core,w,j,prompt=prompt,key=k,valid_at=at,
                               expected_head=j.head,expected_revision=w.revision,disposable=True)
                        first=x["baseline"];p=x["observed"];qual=x["qualification"];rr=x["exact_receipt"]
                        assert first.raw_votes==p.raw_votes
                        assert set(dict(p.retained_votes))<=set(dict(p.raw_votes))
                        assert all(dict(p.raw_votes)[t]==v for t,v in p.retained_votes) and not p.execution_permitted
                        queries.append(dict(phase=phase,kind=kind,key=k,prompt=prompt,valid_at=at,
                            baseline=asdict(first),observed=asdict(p),
                            qualification_status=qual.status if qual else "no_observed_recall",
                            qualification_versions=qual.projection.versions if qual else (),
                            qualification_eligible_ids=qual.eligible_ids if qual else (),
                            native_recalled_ids=x["native_recalled_ids"],native_recall_status=x["native_recall_status"],
                            retained_previous_tick=x["retained_previous_tick"],
                            captures=[asdict(c) for c in x["captures"]],
                            selected=asdict(x["selected"]) if x["selected"] else None,
                            exact_hit_ids=[v[0] for v in rr.hits] if rr else [],
                            exact_query_sha256=rr.query_sha256 if rr else None,
                            final_query_sha256=x["final_query_sha256"],
                            selected_query_differs_from_final=x["selected_query_differs_from_final"],
                            physical_ticks=x["physical_ticks"],execution_permitted=False))
            return dict(seed=seed,vocab_count=len(vocab),observations=observations,queries=queries,
                        training_ticks=sum(x["physical_ticks"] for x in observations),
                        query_ticks=sum(x["physical_ticks"] for x in queries),
                        source_owner_current=w.current(d,w.revision),release_permitted=False)
        finally:core.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[5921,5923,5927]);a=p.parse_args();torch.set_num_threads(1)
    panels=[]
    for seed in a.seeds:
        r=run(seed,a.assets);panels.append(r)
        a.out.write_text(json.dumps(dict(panels=panels,planned_panels=len(a.seeds),completed_panels=len(panels),release_permitted=False),indent=2)+"\n")
        print(seed,r["training_ticks"],r["query_ticks"],"raw",sum(len(x["observed"]["raw_votes"]) for x in r["queries"]),
              "retained",sum(len(x["observed"]["retained_votes"]) for x in r["queries"]),"prior",sum(x["retained_previous_tick"] for x in r["queries"]),"bound",sum(x["selected"] is not None for x in r["queries"]),flush=True)
if __name__=="__main__":main()
