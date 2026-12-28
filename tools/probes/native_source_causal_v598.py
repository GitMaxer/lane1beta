#!/usr/bin/env python3
"""Actual source knowledge training and matched target-blind physiological ablation."""
from __future__ import annotations
import argparse,copy,json,random,shutil,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_language_source_v591 import facts,NEW,STABLE
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import observe_source_fact
from tools.probes.native_full_vocab_retention import first_prefill,generation,observe_windows,verify_window_receipt,rank_metrics,digest,check_vocab
from tools.probes.deep_research.native_memory_causal import ARMS,PhysicalRead,compare_causal_reads

@torch.no_grad()
def probe(core,prompt,answer,ids,cache):
    start=int(core.chemistry.tick);before=digest(core);rows=[];reads=[]
    target=core.encode_text(" "+answer)[0]  # held-out label for scoring ONLY, never in model call
    with core.evaluation_context(external_backup_cache=cache):
        with first_prefill(core) as prefill:
            result=generation(core,prompt,recovery=1,release=True,max_tokens=1)
        scout_ticks=int(core.chemistry.tick)-start
        if len(prefill)!=1 or result.get("generation_route")!="beam_decoder" or result.get("main_beam_entered") is not True:
            raise RuntimeError("actual native first query missing")
        q,snap,pin,read,event=prefill[0]
        if data_sha256({"q":q,"snapshot":snap})!=pin:raise RuntimeError("actual prefill snapshot drift")
        for arm,ablation in ARMS:
            core.load_runtime_state(snap,remove_missing_attributes=True)
            if not torch.equal(torch.get_rng_state(),snap["rng"]["torch"]):raise RuntimeError("prefill RNG mismatch")
            tick=int(core.chemistry.tick)
            with observe_windows(core) as windows:
                tokens,logits,out,_=core._language_token_distribution(q,[],0,use_tdr=True,
                    ablation=ablation,capture_channel_norms=True,mesh_recovery_extra_windows=1)
            end=int(core.chemistry.tick)
            frames,physical=verify_window_receipt(core,out,windows,tick,end,1)
            if tokens!=list(ids):raise RuntimeError("full native candidate inventory changed")
            loop=core.spiking_language_loop
            feature=loop.decoder_input(loop.last_features).detach().cpu().clone()
            has_event=loop.last_spike_nonzero
            if arm=="stock" and (not torch.equal(feature,read) or has_event!=event):raise RuntimeError("stock first step differs from scout")
            native_input=getattr(out,"presented_input",None)
            if not isinstance(native_input,torch.Tensor):raise RuntimeError("actual native presented input missing")
            native_input=native_input.detach().cpu().flatten().clone()
            metrics=rank_metrics(logits,tokens,target,eventful=has_event,eos=core.eos_token_id)
            led=copy.deepcopy(core.last_token_evidence_trace[-1])
            rows.append(dict(arm=arm,ablation=ablation,metrics=metrics,physics=physical,frames=frames,
                             raw_input_sha256=data_sha256(native_input),feature_sha256=data_sha256(feature),
                             logits_sha256=data_sha256(logits),context=led["context"],
                             memory_context_tokens=led["memory_context_tokens"],
                             native_recall=led["recall"],actual_ticks=end-tick,
                             physical_event_hashes=[data_sha256((f.mesh_activity,f.mesh_final_source,f.spikes_by_zone)) for f in out.zone_event_frames]))
            reads.append(PhysicalRead(arm,has_event,native_input,feature,logits.detach().cpu().clone(),
                                      metrics.get("winner"),metrics.get("rank"),end-tick))
            if data_sha256({"q":q,"snapshot":snap})!=pin:raise RuntimeError("ablation changed source snapshot")
        comparison=compare_causal_reads(tuple(reads))
    if int(core.chemistry.tick)!=start or digest(core)!=before:
        raise RuntimeError("paired physical query did not roll back")
    return dict(prompt=prompt,target_first_BPE=target,prefill_query_sha256=data_sha256(q),arms=rows,comparison=comparison,
                scout_ticks=scout_ticks,physical_ticks=scout_ticks+sum(r["actual_ticks"] for r in rows),
                exact_runtime_rollback=True,execution_permitted=False)

def run(seed,assets,out,*,probe_fn=probe,training_query_mode="native",probe_factory=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    t0=time.monotonic();state=dict(seed=seed,status="in_progress",release_permitted=False,training_query_mode=training_query_mode)
    def save():out.write_text(json.dumps(state,indent=2)+"\n")
    with tempfile.TemporaryDirectory(prefix="v598-source-causal-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for n in ("vocab.json","merges.txt"):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3
            ids=tuple(sorted(core._id_to_token_raw));core.spiking_language_loop.ensure_tokens(ids);assert len(ids)==50257
            h=core.life.hippo.episodic;d=h.vsa_dht
            w=VersionedExactDHT(d,scope=data_sha256(("IUPAC V598",seed)),quiescent=True)
            j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True)
            old,new=facts();heads={};obs=[]
            for phase,batch in (("old",old),("revision",new)):
                for f in batch:
                    o=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,
                        previous=heads.get(f.key),modules=("hippocampus","spiking"),query_mode=training_query_mode,disposable=True)
                    r=o["row"];heads[f.key]=r.version_sha256
                    obs.append(dict(phase=phase,key=f.key,version=r.version_sha256,eid=r.claim.native_episode_id,
                                    physical_ticks=o["physical_ticks"],actual_updates=o["train_report"]["spiking_token_updates"]))
            if probe_factory is not None:probe_fn=probe_factory(j)
            w.close(d,expected_revision=w.revision)
            core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
            core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            check_vocab(core,ids)
            state.update(observations=obs,training_ticks=sum(o["physical_ticks"] for o in obs),vocab_count=len(ids),runtime_sha=digest(core),queries=[]);save()
            with ExternalEvaluationBackupCache() as cache:
                for n,v in sorted({**NEW,**STABLE}.items()):
                    for kind,prompt in (("seen",f"What is the chemical symbol for element {n}?"),
                                        ("heldout",f"Which symbol denotes the element whose atomic number is {n}?")):
                        r=probe_fn(core,prompt,v,ids,cache)
                        state["queries"].append(dict(key=n,kind=kind,**r));save()
            state.update(status="complete",query_ticks=sum(x["physical_ticks"] for x in state["queries"]),seconds=time.monotonic()-t0);save()
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[5981,5983])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json";run(seed,a.assets,path)
        r=json.loads(path.read_text());print(seed,r["status"],len(r["queries"]),r["query_ticks"],flush=True)
if __name__=="__main__":main()
