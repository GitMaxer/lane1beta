#!/usr/bin/env python3
"""V27 fresh, full native Flat constructor + real public GPT2 BPE/VSA.

No pretrained model weights, user checkpoint or corpus. Original authored
small controlled color tasks; all registered tokens compete, native
learned EOS, teacher capture and free rollout are disjoint families.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.research.native_continual import SequenceCase,assert_disjoint_sequence_families,capture_training_sequence,compute_projector_proposal,score_closed_loop
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.organism.trainer_handoff import data_sha256

ASSETS={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
        "merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
        "tokenizer.json":"8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"}
# Fixed domain vocabulary, not derived from heldout targets or prompt.
# All 256 byte tokens, common predeclared answer words, native EOS.
WORDS="yes no true false red blue green black white cat dog fish water fire stone copper silver gold light dark one two three four five six seven eight nine ten"
COLORS={"old":("red","blue"),"new":("green","black")}
TRAIN_OBJECTS=("cup","book","lamp")
HELDOUT_OBJECTS=("bowl","coat")


def check_assets(path):
    for filename,digest in ASSETS.items():
        if hashlib.sha256((path/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"unverified public asset: {filename}")


def construct(path,seed,root,controlled):
    data=root/"data/gpt2";data.mkdir(parents=True)
    for filename in ("vocab.json","merges.txt"):shutil.copyfile(path/filename,data/filename)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=True)
    core.dialogue_writes_enabled=False;core.online_learning_enabled=False
    candidates=sorted(set(range(256))|{i for word in WORDS.split() for i in core.encode_text(word)}|{core.eos_token_id})
    core.spiking_language_loop.ensure_tokens(candidates)
    if core.spiking_language_loop.token_ids!=candidates:raise RuntimeError("registered vocab changed")
    # Both arms have the same explicit SLL-only test seam (TDR, apical/
    # episodic/syntax are not the target of this experiment).
    core.tdr_enabled=False;core.episodic_token_evidence_enabled=False;core.ba44_syntax_enabled=False
    cfg=copy.deepcopy(core.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=3
    core.enable_integrated_organism(cfg)
    if controlled:
        for col in core.moe_cortex.columns:
            col.pyr.cfg.stochastic=False;col.pyr.theta.fill_(-80.);col.pyr.theta_base.fill_(-80.)
    core._neuromod_reference=dict(core._raw_neuromod_gains())
    return core


def cases(core,seed,train_count=2,holdout_count=2):
    if not 1<=train_count<=len(TRAIN_OBJECTS) or not 1<=holdout_count<=len(HELDOUT_OBJECTS):
        raise ValueError("invalid bounded family counts")
    out={}
    for stage,colors in COLORS.items():
        train=[];holdout=[]
        for color in colors:
            for i,obj in enumerate(TRAIN_OBJECTS[:train_count]):
                prompt=f"The {color} {obj} is on the table. What color is the {obj}?"
                name=f"{seed}:{stage}:{color}:train:{obj}"
                train.append(SequenceCase(name,name,prompt,stage+"_train",tuple(core.encode_text(color))+(core.eos_token_id,)))
            for i,obj in enumerate(HELDOUT_OBJECTS[:holdout_count]):
                prompt=f"A {color} {obj} rests nearby. Name the color of the {obj}."
                name=f"{seed}:{stage}:{color}:heldout:{obj}"
                holdout.append(SequenceCase(name,name,prompt,stage+"_holdout",tuple(core.encode_text(color))+(core.eos_token_id,)))
        out[stage]=(tuple(train),tuple(holdout))
    assert_disjoint_sequence_families(*(x for group in out.values() for x in group))
    return out


def verify_codec(core,asset,cases_):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(asset/"tokenizer.json"))
    prompts=[c.prompt for pair in cases_.values() for group in pair for c in group]
    prompts += ["Hello, world!","Café déjà vu.","Синяя чашка.","你好世界。","A naïve test — with emoji 🧠."]
    rows=[]
    for text in prompts:
        ids=core.encode_text(text)
        expected=oracle.encode(" "+text.strip(),add_special_tokens=False).ids
        if core.decode_tokens(ids)!=" "+text.strip():raise RuntimeError("native BPE roundtrip mismatch")
        if ids!=expected:raise RuntimeError(f"native vs public tokenizer mismatch: {text}")
        rows.append(dict(text=text,ids=ids,oracle_exact=True,roundtrip=True))
    return rows


@torch.no_grad()
def run(path,seed,controlled,train_count,holdout_count):
    with tempfile.TemporaryDirectory(prefix="lane-public-bpe-") as directory:
        core=construct(path,seed,Path(directory),controlled)
        try:
            loop=core.spiking_language_loop;inventory=cases(core,seed,train_count,holdout_count);codec=verify_codec(core,path,inventory)
            initial=loop.w_projector.clone()
            captures={};reports={}
            def capture(stage):
                captures[stage]=tuple(capture_training_sequence(core,c) for c in inventory[stage][0])
            def evaluate(arm,stages):
                reports[arm]={s:score_closed_loop(core,inventory[s][1],max_tokens=4) for s in stages}
            evaluate("untrained",("old","new"))
            capture("old")
            receipt=lambda c:dict(case_id=c.case_id,positions=c.observed_positions,eventless=c.eventless_positions,
                                    physical_ticks=c.physical_ticks,feature_sha256=data_sha256(c.features),target_ids=c.targets.tolist())
            if not any(len(c.features) for c in captures["old"]):
                return dict(seed=seed,controlled=controlled,registered_vocab=loop.token_ids,codec=codec,
                            capture=[receipt(c) for c in captures["old"]],reports=reports,status="no_eventful_old_training",release_permitted=False)
            old=compute_projector_proposal(loop,captures["old"])["candidate"]
            compact=advance_compact_projector(loop,captures["old"])
            if not torch.equal(old,compact["candidate"]):raise RuntimeError("compact A differs")
            loop.w_projector.copy_(old);evaluate("old_fit",("old",))
            capture("new")
            if not any(len(c.features) for c in captures["new"]):
                return dict(seed=seed,controlled=controlled,registered_vocab=loop.token_ids,codec=codec,
                            capture=[receipt(c) for cc in captures.values() for c in cc],reports=reports,status="no_eventful_new_training",release_permitted=False)
            combined=captures["old"]+captures["new"]
            cumulative=compute_projector_proposal(loop,combined)["candidate"]
            folded=advance_compact_projector(loop,captures["new"],prior=compact["state"],expected_prior_sha256=compact["state_sha256"])
            if not torch.equal(cumulative,folded["candidate"]):raise RuntimeError("compact B differs")
            candidates={"new_only":compute_projector_proposal(loop,captures["new"])["candidate"],"cumulative":cumulative}
            try:
                protected=compute_projector_proposal(loop,captures["new"],previous=old,protected=captures["old"])
                candidates["protected"]=protected["candidate"]
                protected_status={"status":"proposed","retention":protected["retention"]}
            except RuntimeError as err:
                candidates["protected"]=old.clone()
                protected_status={"status":"constraint_abstain","reason":str(err)}
            for arm,w in candidates.items():
                loop.w_projector.copy_(w);evaluate(arm,("old","new"))
            loop.w_projector.copy_(initial)
            return dict(seed=seed,controlled=controlled,registered_vocab=loop.token_ids,codec=codec,
                        capture=[receipt(c) for cc in captures.values() for c in cc],reports=reports,status="completed",
                        compact_clean_rebuild_equal=True,protected_status=protected_status,release_permitted=False)
        finally:core.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[709,719,727]);p.add_argument("--mode",choices=("stock","controlled","both"),default="both")
    p.add_argument("--train-count",type=int,default=2);p.add_argument("--holdout-count",type=int,default=2)
    p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    modes=(False,True) if a.mode=="both" else (a.mode=="controlled",)
    runs=[]
    for seed in a.seeds:
        for controlled in modes:
            r=run(a.assets,seed,controlled,a.train_count,a.holdout_count);runs.append(r)
            (d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
            print(seed,controlled,r["status"],{k:{g:z["exact"] for g,z in v.items()} for k,v in r["reports"].items()},flush=True)
    summary=[]
    for r in runs:
        summary.append(dict(seed=r["seed"],controlled=r["controlled"],status=r["status"],codec_exact=len(r["codec"]),
          registered_vocab=len(r["registered_vocab"]),training_positions=sum(c["positions"] for c in r["capture"]),
          training_ticks=sum(c["physical_ticks"] for c in r["capture"]),eventless_training=sum(c["eventless"] for c in r["capture"]),
          groups={k:{g:{m:z[m] for m in ("cases","exact","first_correct","learned_eos","eventless","physical_ticks")} for g,z in v.items()} for k,v in r["reports"].items()}))
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
