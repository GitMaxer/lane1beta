#!/usr/bin/env python3
"""Real IUPAC versioned source observations, actual native BPE training and free output."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import date
import hashlib,json,random,shutil,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import SourceFact,observe_source_fact
from tools.probes.deep_research.native_knowledge_archive import encode_archive,decode_archive

OLD_URL="https://iupac.org/discovery-and-assignment-of-elements-with-atomic-numbers-113-115-117-and-118/"
NEW_URL="https://iupac.org/iupac-announces-the-names-of-the-elements-113-115-117-and-118/"
STABLE_URL="https://iupac.org/what-we-do/periodic-table-of-elements/periodic-table-archives/"
OLD_VALID=date(2015,12,30).toordinal()
NEW_VALID=date(2016,11,28).toordinal()
STABLE_VALID=date(2012,6,11).toordinal()
OLD={113:"Uut",115:"Uup",117:"Uus",118:"Uuo"}
NEW={113:"Nh",115:"Mc",117:"Ts",118:"Og"}
STABLE={114:"Fl",116:"Lv"}

def facts():
    def fact(n,v,url,pub,t):
        return SourceFact((str(n),"chemical-symbol","IUPAC"),"IUPAC",url,pub,t,
                          f"What is the chemical symbol for element {n}?"," "+v)
    old=tuple(fact(n,v,OLD_URL,"2015-12-30",OLD_VALID) for n,v in OLD.items())
    stable=tuple(fact(n,v,STABLE_URL,"2012-06-11",STABLE_VALID) for n,v in STABLE.items())
    new=tuple(fact(n,v,NEW_URL,"2016-11-30",NEW_VALID) for n,v in NEW.items())
    return old+stable,new

def generation_cases(mapping):
    return tuple(GenerationCase(str(n),f"heldout-element-{n}",f"Give the symbol of atomic number {n}.",(v,))
                 for n,v in sorted(mapping.items()))

def sha_file(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def snapshot(h,d):
    from ziwago.cortex.moe_cortex import export_runtime_tree
    return data_sha256((export_runtime_tree(h),torch.get_rng_state()))

def run(seed,mode,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    t0=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="v591-iupac-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for name in ("vocab.json","merges.txt"):shutil.copyfile(assets/name,target/name)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            old,new=facts()
            # Stock spiking training registers all loaded BPE IDs. Pre-register
            # the entire vocabulary for BOTH arms, never a target shortlist.
            vocab=sorted(core._id_to_token_raw)
            assert len(vocab)==50257 and core.eos_token_id in vocab
            core.spiking_language_loop.ensure_tokens(vocab)
            assert tuple(sorted(core.spiking_language_loop.token_ids))==tuple(vocab)
            h=core.life.hippo.episodic;d=h.vsa_dht
            w=VersionedExactDHT(d,scope=data_sha256(("IUPAC V591",seed,mode)),quiescent=True)
            j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True)
            heads={};rows=[];queries={};checks=0;live_results=[]
            modules=("hippocampus","spiking") if mode=="joint" else ("hippocampus",)
            contexts={}
            def generate(label,mapping):
                # Native evaluation rollback deliberately replaces some
                # container/tuple identities. Never run it on the journal's
                # live V586 owner; evaluate independent disposable restoration.
                before=snapshot(h,d);tick=core.chemistry.tick
                py=random.getstate();np_rng=np.random.get_state();torch_rng=torch.get_rng_state().clone()
                exported=core.export_runtime_state()
                pin=data_sha256(exported)
                evaluator=None
                try:
                    evaluator=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
                         cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
                    evaluator.load_runtime_state(exported,remove_missing_attributes=True)
                    if data_sha256(evaluator.export_runtime_state(reuse_tensors=True,versions={}))!=pin:
                        raise ValueError("independent evaluation owner logical restore mismatch")
                    rep=run_native_generation_probe(evaluator,generation_cases(mapping),max_tokens=4,
                             max_physical_ticks=1000,max_seconds=180.)
                    if data_sha256(evaluator.export_runtime_state(reuse_tensors=True,versions={}))!=pin:
                        raise ValueError("independent evaluation rollback state mismatch")
                    rep.update(independent_owner=True,initial_runtime_sha256=pin,rollback_runtime_sha256=pin)
                    contexts[label]=rep
                except (ValueError,RuntimeError,TimeoutError) as exc:
                    contexts[label]=dict(status="blocked_native_free_generation",error=str(exc),release_permitted=False)
                finally:
                    if evaluator is not None:evaluator.close()
                    random.setstate(py);np.random.set_state(np_rng);torch.set_rng_state(torch_rng)
                    del exported
                assert core.chemistry.tick==tick and snapshot(h,d)==before and w.current(d,w.revision)
            generate("untrained",{**OLD,**STABLE})
            for phase,batch in (("old",old),("revision",new)):
                for f in batch:
                    previous=heads.get(f.key)
                    o=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,
                                          previous=previous,modules=modules,disposable=True)
                    r=o["row"];heads[f.key]=r.version_sha256;queries[r.version_sha256]=o["query"]
                    expected=tuple(core.encode_text(f.answer))+ (core.eos_token_id,)
                    assert r.value_sha256==data_sha256(expected) and r.binding.source_sha256==f.digest()
                    assert o["terminal_tick"]==r.binding.observed_tick
                    assert tuple(sorted(core.spiking_language_loop.token_ids))==tuple(vocab)
                    before=snapshot(h,d)
                    rep=j.qualify(f.key,o["query"],o["receipt"],valid_at=f.valid_from,
                                  expected_head=j.head,expected_revision=w.revision)
                    assert rep.status=="eligible_agreement" and rep.eligible_ids==(r.claim.native_episode_id,)
                    assert snapshot(h,d)==before and j.validate_eligibility(o["query"],o["receipt"],rep)
                    checks+=1
                    status=o["train_report"]["pair_training_statuses"][0]
                    rows.append(dict(phase=phase,fact=asdict(f),source_record_sha=f.digest(),native_episode=r.claim.native_episode_id,
                                     source_version=r.version_sha256,value_sha256=r.value_sha256,terminal_tick=o["terminal_tick"],
                                     physical_ticks=o["physical_ticks"],terminal_receipt=o["terminal_receipt"],
                                     spiking_updates=o["train_report"]["spiking_token_updates"],pair_status=status.get("status"),
                                     exact_source_receipt=o["receipt"].receipt_sha256,eligible_ids=rep.eligible_ids,
                                     journal_transaction=r.transaction,expected_target_ids=expected))
                generate(phase,{**(OLD if phase=="old" else NEW),**STABLE})
            # Explicit bitemporal source oracle. These are structured source
            # facts, not freely generated answers. Qualification is exact
            # self-query of preserved source cue, not held-out natural query.
            historical_checks=0
            for n in (*OLD,*STABLE):
                k=str(n),"chemical-symbol","IUPAC"
                for at,tx in ((OLD_VALID,len(old)),(NEW_VALID,len(old)),(OLD_VALID,len(old)+len(new)),(NEW_VALID,len(old)+len(new))):
                    value=STABLE.get(n) or (NEW[n] if at>=NEW_VALID and tx>len(old) else OLD[n])
                    p=j.project(k,valid_at=at,known_at=tx,expected_head=j.head)
                    assert p.status=="agreement" and p.value_sha256==data_sha256(tuple(core.encode_text(" "+value))+(core.eos_token_id,))
                    historical_checks+=1
                for at in (OLD_VALID,NEW_VALID):
                    p=j.project(k,valid_at=at,known_at=j.transaction,expected_head=j.head)
                    version,=p.versions;row=next(r for r in j.rows if r.version_sha256==version)
                    q=queries[version];rr=w.query(d,q,expected_revision=w.revision,top_k=len(d.episodes_vsa))
                    before=snapshot(h,d);qual=j.qualify(k,q,rr,valid_at=at,expected_head=j.head,expected_revision=w.revision)
                    assert qual.status=="eligible_agreement" and qual.eligible_ids==(row.claim.native_episode_id,)
                    assert j.validate_eligibility(q,rr,qual) and snapshot(h,d)==before;checks+=1
                    live_results.append(dict(key=k,valid_at=at,version=version,return_ids=qual.eligible_ids,raw_hit_ids=[x[0] for x in rr.hits]))
            raw,pin=encode_archive(j.audit(expected_head=j.head),expected_head=j.head)
            archive=decode_archive(raw,expected_pin=pin)
            w.close(d,expected_revision=w.revision)
            for n in (*OLD,*STABLE):
                k=str(n),"chemical-symbol","IUPAC"
                for at in (OLD_VALID,NEW_VALID):
                    assert archive.project(k,valid_at=at,known_at=j.transaction,expected_pin=pin)==j.project(k,valid_at=at,known_at=j.transaction,expected_head=j.head)
            return dict(seed=seed,mode=mode,tokenizer_sha256=core.tokenizer_sha256,registered_vocabulary_count=len(vocab),registered_vocabulary_sha256=data_sha256(tuple(vocab)),
                        actual_observations=rows,training_ticks=sum(r["physical_ticks"] for r in rows),
                        real_spiking_updates=sum(r["spiking_updates"] for r in rows),
                        historical_checks=historical_checks,source_self_query_eligibility=live_results,
                        owner_rng_unchanged_checks=checks,archive_pin=asdict(pin),archive_roundtrip=True,
                        heldout_free_generation=contexts,seconds=time.monotonic()-t0,release_permitted=False)
        finally:core.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[5911,5913,5917]);p.add_argument("--modes",nargs="+",choices=("hippocampus","joint"),default=["hippocampus","joint"])
    a=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in a.seeds:
        for mode in a.modes:
            r=run(seed,mode,a.assets);out.append(r)
            # Checkpoint after each entire panel, never label partial as full.
            a.out.write_text(json.dumps(dict(asset_sha256={n:sha_file(a.assets/n) for n in ("vocab.json","merges.txt")},
                source_urls=[OLD_URL,NEW_URL,STABLE_URL],planned_panels=len(a.seeds)*len(a.modes),completed_panels=len(out),
                panels=out,release_permitted=False),indent=2)+"\n")
            print("Panel",seed,mode,r["training_ticks"],r["real_spiking_updates"],
                  [(k,v.get("status"),v.get("completed_correct"),v.get("case_count")) for k,v in r["heldout_free_generation"].items()],flush=True)
if __name__=="__main__":main()
