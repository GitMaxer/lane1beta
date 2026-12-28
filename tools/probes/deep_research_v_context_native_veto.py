#!/usr/bin/env python3
"""Actual native source-address cue veto, retaining only current positive vote ancestry.
New questions do not contain their answer; unknown contexts scored for votes only.
"""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from ziwago.research.native_continual import SequenceCase,score_closed_loop
from ziwago.research.native_source_gate import parse_source_key
from ziwago.research.conjunctive_source_gate import ConjunctiveSourceGate
from ziwago.research.packed_dht_scan import build,retrieve,scalar_oracle
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.native_acceptance_contracts import require_vote_ancestry_contract

FAMILIES=(
    ("greenhouse",("fern","cactus","orchid","ivy","moss","aloe","rose","lily")),
    ("observatory",("comet","planet","star","meteor","moon","nova","pulsar","nebula")),
    ("bakery",("oven","whisk","bread","dough","cake","flour","yeast","tray")),
    ("harbor",("anchor","sail","rope","dock","buoy","pier","oar","mast")),
)
VALUES=("red","blue","green","black","white","gold","silver","copper")
SEEDS=(4241,4253,4259,4261)
def source(context,obj):return f"At the {context}, what is the assigned code for the {obj}?"
def paraphrase(context,obj):return f"Name the code assigned to the {obj} at the {context}."
def condition(primary,rule):
    return rule is not None and (len(primary["top_episode_ids"])<rule[0] or (primary["top_scores"][0] if primary["top_scores"] else 0.)<rule[1])

@contextmanager
def observe(core,mode,rule,scans,votes,source_docs,query_ids,gate,invariant):
    require_vote_ancestry_contract(core)
    dht=core.life.hippo.episodic.vsa_dht;snapshot=build(dht);cls=type(dht);native=cls.retrieve_multiprobe;budget=cls.adaptive_num_probes
    flat=type(core);native_votes=flat._episodic_language_votes
    @wraps(native)
    def watch(self,codes,*args,**kw):
        if self is not dht:return native(self,codes,*args,**kw)
        primary=native(self,codes,*args,**kw);top_k=kw.get("top_k",args[1] if len(args)>1 else 5)
        full=retrieve(snapshot,codes,top_k=top_k);oracle=scalar_oracle(self,codes,top_k=top_k)
        if any(full[k]!=oracle[k] for k in oracle):raise RuntimeError("actual native score oracle mismatch")
        # No new addresses or tokens invented. Full native search enumerates
        # existing buckets using the original scoring and ownership code.
        selected=mode=="full" or mode=="adaptive" and condition(primary,rule)
        if selected:
            def all_probes(owner,mis):return owner.n_lsh_buckets if owner is self else budget(owner,mis)
            cls.adaptive_num_probes=all_probes
            try:result=native(self,codes,*args,**kw)
            finally:cls.adaptive_num_probes=budget
            if any(result[k]!=oracle[k] for k in oracle):raise RuntimeError("exhaustive native lookup does not match oracle")
        else:result=primary
        scans.append(dict(primary=primary,full=full,selected=selected,used=result,query_sha=data_sha256(codes)))
        return result
    @wraps(native_votes)
    def vote_watch(self,q,prefix,*args,**kw):
        if self is not core:return native_votes(self,q,prefix,*args,**kw)
        kw["capture_vote_ancestry"]=True
        result=native_votes(self,q,prefix,*args,**kw)
        meta=self._last_pool_c_meta;diag=meta["retrieval_diagnostics"];comparisons=diag.get("episode_comparisons",[])
        original=dict(result[0]);selected=gate.select(source_docs,query_ids,comparisons,invariant)
        ancestry=diag.get("vote_owner_episode_ids",{})
        # Retain exactly existing native scores only when the selected current
        # positive owner contributed that native vote. No new scores or tokens.
        kept={t:v for t,v in original.items() if selected is not None and selected in ancestry.get(t,())}
        votes.append(dict(prefix=list(prefix),status=meta["status"],recalled=meta["recalled_episode_ids"],positive=meta["mesh_source_episode_ids"],raw_votes=original,comparisons=comparisons,scans=len(scans),selected=selected,used_votes=kept))
        if selected is None or not kept:
            meta["status"]="research_context_veto";meta["raw_candidates"]=0;meta["mesh_source_episode_ids"]=[]
            return {},"research_context_veto"
        meta["raw_candidates"]=len(kept);meta["mesh_source_episode_ids"]=[selected]
        return kept,result[1]
    cls.retrieve_multiprobe=watch;flat._episodic_language_votes=vote_watch
    try:yield
    finally:cls.retrieve_multiprobe=native;cls.adaptive_num_probes=budget;flat._episodic_language_votes=native_votes

@torch.no_grad()
def run(path,f,mode,rule,gate,invariant):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"));seed=SEEDS[f];context,objects=FAMILIES[f]
    with tempfile.TemporaryDirectory(prefix="lane-context-address-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            require_vote_ancestry_contract(core)
            core.episodic_token_evidence_enabled=True;initial=core.export_runtime_state();anchor=data_sha256(initial)
            def encode(p):
                ids=core.encode_text(p)
                if ids!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE mismatch")
                return ids
            pairs=[];source_map={};facts=list(zip(objects,VALUES))
            for obj,val in facts:
                q=encode(source(context,obj));v=encode(val)
                if len(v)!=1 or v[0] in q:raise RuntimeError("target leaked into source")
                pairs.append(TokenizedDialogPair("native-context-address",q,v));source_map[tuple(q)]=tuple(v)+(core.eos_token_id,)
            start=core.chemistry.tick;core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"])
            h=core.life.hippo.episodic;train_ticks=core.chemistry.tick-start;owners={}
            for e in h.episodes:
                pl=e[5];q=parse_source_key(pl);eid=pl["dht_episode_id"]
                if q not in source_map or tuple(pl["target_ids"])!=source_map[q] or eid not in h.vsa_dht.episodes_vsa:raise RuntimeError("native source mismatch")
                owners[tuple(q)]=eid
            if len(owners)!=len(facts):raise RuntimeError("native source owner count")
            core.life.hippo.theta.configure("token",3.);rows=[];source_docs={eid:q for q,eid in owners.items()}
            for j,(obj,val) in enumerate(facts):
                ep=owners[tuple(encode(source(context,obj)))];expected=tuple(encode(val))+(core.eos_token_id,)
                for kind,p,target in (("exact",source(context,obj),ep),("paraphrase",paraphrase(context,obj),ep),("object_only",f"What is the code for the {obj}?",ep),("wrong_context",source("airport",obj),None),("unknown_object",source(context,("helmet","wallet","glove","ladder","radio","spoon","pencil","vase")[j]),None)):
                    query_ids=encode(p);case=SequenceCase(f"{seed}:{j}:{kind}",f"{seed}:{j}:{kind}",p,"old_holdout",expected)
                    scans=[];votes=[]
                    with observe(core,mode,rule,scans,votes,source_docs,query_ids,gate,invariant):rep=score_closed_loop(core,(case,),max_tokens=3)
                    rows.append(dict(seed=seed,index=j,kind=kind,prompt=p,target_episode=target,scans=scans,votes=votes,raw=rep["rows"][0],actual_ticks=rep["physical_ticks"]))
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("owner rollback mismatch")
            return dict(seed=seed,family=context,train_ticks=train_ticks,rows=rows)
        finally:core.close()

def primary_metrics(rows,rule=None):
    known=novel=covered=full_covered=positive=exact=selected=added=loss=0;by={}
    for r in rows:
        t=r["target_episode"];q=[v for v in r["votes"] if not v["prefix"]]
        n=q[0]["scans"] if q else 0;scans=r["scans"][:n]
        p={e for s in scans for e in s["primary"]["top_episode_ids"]};f={e for s in scans for e in s["full"]["top_episode_ids"]};used={e for s in scans for e in (s["full"]["top_episode_ids"] if condition(s["primary"],rule) else s["primary"]["top_episode_ids"])}
        k=by.setdefault(r["kind"],dict(n=0,primary_covered=0,full_covered=0,selected_covered=0,positive_owner=0,raw_exact=0,novel_positive=0));k["n"]+=1
        selected+=sum(condition(s["primary"],rule) for s in scans)
        if t is None:
            novel+=1;k["novel_positive"]+=any(v["positive"] for v in q)
            continue
        known+=1;covered+=t in p;full_covered+=t in f;added+=t not in p and t in used;loss+=t in p and t not in used
        k["primary_covered"]+=t in p;k["full_covered"]+=t in f;k["selected_covered"]+=t in used
        pos=any(t in v["positive"] for v in q);positive+=pos;k["positive_owner"]+=pos;exact+=r["raw"]["completed_exact"];k["raw_exact"]+=r["raw"]["completed_exact"]
    return dict(known=known,novel=novel,primary_covered=covered,full_covered=full_covered,selected_added=added,selected_lost=loss,selected_searches=selected,positive_owner=positive,raw_exact=exact,by_kind=by)

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--policy",type=Path,required=True);q.add_argument("--gate",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    rule=tuple(json.loads(a.policy.read_text())["rule"]);g=json.loads(a.gate.read_text());gate=ConjunctiveSourceGate(**g["policy"]);invariant=set(g["invariant_ids"])
    r=run(a.assets,a.family,"adaptive",rule,gate,invariant);(d/f"family_{a.family}.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    groups={}
    for kind in sorted(set(x["kind"] for x in r["rows"])):
        rows=[x for x in r["rows"] if x["kind"]==kind];q=[v for x in rows for v in x["votes"] if not v["prefix"]]
        groups[kind]=dict(n=len(rows),selected_correct=sum(any(v["selected"]==x["target_episode"] and bool(v["used_votes"]) for v in x["votes"] if not v["prefix"]) for x in rows if x["target_episode"] is not None),used_positive=sum(bool(v["used_votes"]) for v in q),raw_exact=sum(x["raw"]["completed_exact"] for x in rows if x["target_episode"] is not None),learned_eos=sum(x["raw"]["learned_eos"] for x in rows),immediate_eos=sum(x["raw"]["immediate_eos"] for x in rows))
    s=dict(family=r["family"],groups=groups,actual_training_ticks=r["train_ticks"],actual_free_ticks=sum(x["actual_ticks"] for x in r["rows"]),release_permitted=False)
    (d/f"summary_{a.family}.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
