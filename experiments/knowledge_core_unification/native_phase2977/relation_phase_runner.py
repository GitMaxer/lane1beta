#!/usr/bin/env python3
"""Fresh prospective short relation phase pilot. Seed2977, 12 lessons/120 ticks.

No A72 repeat: fixed 4 contextual slots, 8 unique train wrappers, distinct
held wrappers and negative sources, stock/context/onset-phase fresh arms.
Whole native teacher, source writer, full vocabulary and physical ticks.
"""
import argparse,hashlib,json,random,resource,subprocess,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import relation_preflight as prep
import relation_writer as rw
import relation_query as rq
import relation_phase_scope as phase
import panel as rp
from pilot_scope import capture_bank
from ziwago.organism.trainer_handoff import data_sha256

SEED=2977
ARMS=("stock","context_all","context_onset")
SCOPE_SHA="8e573b60cb2f126e1329f1032d9e1474a2690d8ee1fe67827eea9e442621dd29"
TRAIN0=("train-0-0-giver-0","train-1-0-giver-0","train-0-1-giver-0","train-1-1-giver-0")
TRAIN1=tuple(k[:-1]+"1"for k in TRAIN0)
SCHEDULE=(TRAIN0,TRAIN1[1:]+TRAIN1[:1],TRAIN0[2:]+TRAIN0[:2])
HELD=("held-0-0-giver","held-1-0-giver","held-0-1-giver","held-1-1-giver")
NEGATIVE=prep.NEGATIVE
COMMON_REFERENCE="cf7679d0" # root verified current common; actual checkout SHA/tree also mandatory
def req(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def git(repo,*args):
    return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
def verify(a):
    req(type(a.repo_head)is str and len(a.repo_head)==40 and all(c in "0123456789abcdef"for c in a.repo_head),"exact explicit checkout head")
    req(git(a.repo,"rev-parse","HEAD")==a.repo_head and not git(a.repo,"status","--short","--untracked-files=no"),"exact clean tracked checkout")
    req(sha(Path(phase.__file__).read_bytes())==SCOPE_SHA and
        all(sha(Path(m.__file__).read_bytes())==h for m,h in(prep.PINS|orig.PINS|rq.PINS|rw.PINS).items()),"exact reviewed research source")
    req(len(set(TRAIN0+TRAIN1))==8 and not (set(TRAIN0+TRAIN1)&set(HELD+NEGATIVE)),"disjoint fixed source schedule")
    return git(a.repo,"rev-parse","HEAD^{tree}")
def run(a,emit):
    tree=verify(a)
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    req(orig.ar.available()>=5033165,"resource start")
    start=time.monotonic()
    def guard():
        req(time.monotonic()-start<900 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1572864,"bounded fresh owner")
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
    writer=None
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=rp.source_panel();facts=rp.observed_facts();rows=prep.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
        req(all(mapping[k]["split"]=="train"for k in TRAIN0+TRAIN1)and all(mapping[k]["split"]=="held_wrapper"for k in HELD)and all(mapping[k]["split"]=="negative"for k in NEGATIVE),"exact source cohort splits")
        decl=[e.declare()for e in events];initial=nr.digest(core)
        emit(dict(stage="start",seed=SEED,arm=a.arm,declared_common=COMMON_REFERENCE,actual_repo_head=a.repo_head,actual_repo_tree=tree,source=orig.ar.RUNTIME,owner=initial,cases=rows,source_declaration=decl,schedule=SCHEDULE,held=HELD,negative=NEGATIVE,max_tokens=2,release_permitted=False))
        req(core.chemistry.tick==0,"fresh native clock")
        if a.arm!="stock":
            writer=rw.RelationWriter(core,events,facts)
            controllers={m:rq.RelationQuery(core,writer,m,emit)for m in ("context","fact")}
        else:controllers={}
        def panel(keys,tag,mode="stock",transport="all",fact="all"):
            guard()
            if mode=="stock":
                return orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,tag,mode,None,emit,guard,max_tokens=2)
            with phase.scope(transport,fact) as policy_pin:
                emit(dict(stage="phase_panel_begin",tag=tag,mode=mode,transport=transport,fact=fact,scope_pin=policy_pin))
                result=orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,tag,mode,controllers[mode],emit,guard,max_tokens=2)
            for k,r in result.items():
                ev=[x for x in r["scoped"]if x["stage"]=="relation_token_result"]
                mts=[x for x in r["scoped"]if x["stage"]=="relation_token_transport"]
                aps=[x for x in r["scoped"]if x["stage"]=="relation_apical"]
                req(len(ev)==len(mts)==len(aps)==len(r["ranks"]),"full actual token receipts")
                for e,m,p,rank in zip(ev,mts,aps,r["ranks"],strict=True):
                    req(e["pos"]==m["pos"]==p["pos"]==rank["position"] and e["prefix"]==m["prefix"]==p["prefix"]==rank["prefix"] and e["score_f32_sha256"]==rank["score_f32_sha256"] and e["eventful"]==rank["eventful"],"native token/rank actual join")
                    req(m["phase_transport"]==p["phase_transport"]==transport and m["phase_fact"]==p["phase_fact"]==fact and not m["target_input"] and not p["onset_target_injected"],"exact phase scope receipt")
                    if transport=="onset"and m["pos"]>0:
                        req(not m["applied"]and m["native_mesh_sha"]==m["transported_mesh_sha"],"continuation must use original native input")
                    if mode!="fact"or(fact=="continuation"and p["pos"]==0):
                        req(p["trace_status"]!="unique","fact read outside actual permitted phase")
                    if k in NEGATIVE:req(p["trace_status"]!="unique","negative source fact authority")
            return result
        baseline=panel(HELD,"stock-initial")
        repeat=panel(HELD,"stock-repeat")
        req(all(all(baseline[k][f]==repeat[k][f]for f in("actual","ranks","receipts","events","owner_after"))for k in HELD),"exact pristine stock repeat")
        ah,body=orig.anchor(core,rows,decl,baseline,nr,SEED)
        emit(dict(stage="initial_anchor",sha256=ah,body=body))
        if a.arm!="stock":req(ah==a.stock_anchor_sha,"actual stock initial-only anchor mismatch")
        req(nr.digest(core)==initial and core.chemistry.tick==0,"pristine owner/clock exact")
        if not all(r["exact"]is False and r["ranks"] and r["ranks"][0]["eventful"]for r in baseline.values()):
            emit(dict(stage="terminal",status="NOT_ACCEPTED",reason="pristine held not all eventful wrong",training_started=False,release_permitted=False,seed=SEED,arm=a.arm));return
        training_policy="onset" if a.arm=="context_onset"else"all"
        learned=[]
        for wave,keys in enumerate(SCHEDULE,1):
            guard();scheduled=[mapping[k]for k in keys]
            if a.arm=="stock":
                r=orig.train_wave(core,Flat,scheduled,Pair,wave,"stock",None,None,emit,nr,guard)
            else:
                with phase.scope(training_policy,"continuation")as policy_pin:
                    emit(dict(stage="phase_training_begin",wave=wave,transport=training_policy,fact="withheld_context_mode",scope_pin=policy_pin))
                    r=orig.train_wave(core,Flat,scheduled,Pair,wave,"context",writer,controllers["context"],emit,nr,guard)
            req(r["physical_ticks"]==40 and core.chemistry.tick==40*wave,"actual fixed training clock")
            if writer is not None:
                counts=writer.fact_bank.counts()
                req(len(writer.rows)==2 and counts["events"]==4*wave and counts["facts"]==4 and not counts["quarantined"],"actual contextual native writer/trace inventory")
            learned.append(r)
            emit(dict(stage="wave_anchor",wave=wave,owner=nr.digest(core),clock=int(core.chemistry.tick),W=data_sha256(core.spiking_language_loop.w_projector),bank=None if writer is None else capture_bank(writer.ro).digest(),sidecar=None if writer is None else writer._digest_rows(),fact_counts=None if writer is None else writer.fact_bank.counts()))
        def pin():
            p=dict(owner=nr.digest(core),W=data_sha256(core.spiking_language_loop.w_projector),clock=int(core.chemistry.tick))
            if writer is not None:p.update(bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),fact_counts=writer.fact_bank.counts(),index_counts=writer.index.counts(),trace=data_sha256([writer.ro.w_episode_trace,writer.ro.w_episode_trace_len]))
            return p
        post=pin();req(post["clock"]==120,"complete fixed native training clock")
        def summarize(group):
            result={}
            for k,r in group.items():
                if r["expected"] is None:continue
                actual=r["actual"]["decision_ids"];ranks=r["ranks"]
                first_event=bool(ranks and ranks[0]["eventful"])
                first_correct=bool(first_event and actual and actual[0]==r["expected"][0])
                aps=[x for x in r["scoped"]if x["stage"]=="relation_apical"and x["trace_status"]=="unique"]
                sels=[x for x in r["scoped"]if x["stage"]=="relation_selected"and x["authority"]]
                result[k]=dict(exact=bool(r["exact"]),first_eventful=first_event,first_correct=first_correct,
                               immediate_eos=bool(actual and actual[0]==orig.ar.EOS),learned_eos=bool(r["actual"]["learned_eos"]),
                               decision_ids=actual,eventless=r["actual"]["eventless_decisions"],physical_ticks=r["actual"]["physical_ticks"],
                               source_authorized=bool(sels),actual_apical_positions=[x["pos"]for x in aps])
            held=[result[k]for k in HELD if k in result];train=[v for k,v in result.items()if k in TRAIN0]
            pairs=sum(bool(result.get(HELD[i],{}).get("exact")and result.get(HELD[i+1],{}).get("exact"))for i in(0,2))
            return dict(held_exact=sum(x["exact"]for x in held),held_total=len(held),held_first_correct=sum(x["first_correct"]for x in held),held_eventful=sum(x["first_eventful"]for x in held),held_both_context_pairs=pairs,train_exact=sum(x["exact"]for x in train),train_total=len(train),rows=result)
        summaries={}
        def checked(keys,tag,mode="stock",transport="all",fact="all"):
            group=panel(keys,tag,mode,transport,fact)
            req(pin()==post,"actual post-owner/clock/sidecar restoration")
            emit(dict(stage="rewind",tag=tag,**post));return group
        if a.arm=="stock":
            summaries["stock"]=summarize(checked(TRAIN0+HELD,"post-stock"))
            checked(NEGATIVE,"negative-stock")
        else:
            summaries["context_all"]=summarize(checked(TRAIN0+HELD,"post-context-all","context","all","all"))
            summaries["context_onset"]=summarize(checked(TRAIN0+HELD,"post-context-onset","context","onset","continuation"))
            summaries["fact_all"]=summarize(checked(HELD,"post-fact-all","fact","all","all"))
            summaries["fact_continuation"]=summarize(checked(HELD,"post-fact-continuation","fact","all","continuation"))
            summaries["phase_fact_continuation"]=summarize(checked(HELD,"post-phase-fact-continuation","fact","onset","continuation"))
            checked(NEGATIVE,"negative-phase-fact","fact",training_policy,"continuation")
        emit(dict(stage="terminal",status="COMPLETE",seed=SEED,arm=a.arm,train_ticks=120,lesson_count=12,
                  train_scored=sum(x["scored"]for x in learned),train_eventless=sum(x["eventless"]for x in learned),summaries=summaries,
                  final_owner=post,strict_any_held=any(x["held_exact"]==4 and x["held_both_context_pairs"]==2 for x in summaries.values()),
                  B_started=False,release_permitted=False,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    finally:
        if writer is not None:writer.close()
        core.close()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True);p.add_argument("--repo-head",required=True);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--stock-anchor-sha");p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    req((a.arm=="stock"and a.stock_anchor_sha is None)or(a.arm!="stock"and type(a.stock_anchor_sha)is str and len(a.stock_anchor_sha)==64),"actual initial-only stock anchor required")
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n"
            req(f.tell()+len(line)<=300*1024**2,"evidence size bound")
            f.write(line);f.flush()
        try:run(a,emit)
        except BaseException as e:
            emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=="__main__":main()
