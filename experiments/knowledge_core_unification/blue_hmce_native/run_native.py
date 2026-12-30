#!/usr/bin/env python3
"""Actual native CA3→Cortex/Mesh→SLL candidate experiment.

No default layout change. Uses pinned UKC observers and isolated disposable
owner, native free full-vocab generation, genuine learned EOS and exact
restore. Mechanical preflight is not acquisition/retention evidence.
"""
from __future__ import annotations
import argparse,contextlib,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import acquired_position_runner as ar
import fresh_source_alias_capture as cap
import fallback_native_acquisition_2917 as a2917
import native_adapter as na
import source_panel as sp

PINS={
    ar:"41c153964f1025b85fb661b6aa7a5269b21b9b73dca6ce9f7592c9e451d09ca8",
    cap:"c3c58daa8072b09de0bd7da19b6af00e2e888caf2a8c876b1e8cafc8ac4f5457",
    a2917:"11904658a9b5e9f6a2d7a4be58715ea1b33e4cba5a23658514146f09d408d577",
}
EOS=50256
def req(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()

def freeze(core,source_list):
    truth={**sp.teacher_inventory("A"),**sp.teacher_inventory("B")}
    rows=[]
    for s in source_list:
        ids=tuple(core.encode_text(s.prompt))
        resp=truth.get(s.source_id)
        out=tuple(core.encode_text(resp)) if resp is not None else ()
        req(ids and EOS not in ids and EOS not in out,"actual native BPE")
        req(resp is None or len(out)==1 and core.decode_tokens(list(out)).strip()==resp,"single exact teacher BPE")
        rows.append(dict(key=s.source_id,prompt=s.prompt,prompt_ids=ids,response=resp,response_ids=out,split=s.split,phase=s.phase,template=s.template,raw_sha=s.digest))
    req(len({x["prompt_ids"]for x in rows})==len(rows),"distinct native prompt BPE")
    return rows

def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,atlas,all_sources,emit,guard,scope_enabled=True):
    out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector)
    with nr.ExternalEvaluationBackupCache()as cache:
        for x in rows:
            guard();before=int(core.chemistry.tick)
            want=list(x["response_ids"])+[EOS] if x["response"] is not None else []
            ref=GenerationCase(x["key"],x["key"],x["prompt"],(x["response"] or "diagnostic-only",))
            geom=[]
            with core.evaluation_context(external_backup_cache=cache):
                with contextlib.ExitStack()as stack:
                    scope=None
                    if scope_enabled:
                        scope=stack.enter_context(na.NativeScope(core,atlas,mode,all_sources,geom.append).scope())
                    events=stack.enter_context(cap.observe_source(core,"stock"))
                    ranks,receipts=stack.enter_context(observe(core,want,ids,1))
                    gen=core.pure_neural_generate_response(x["prompt"],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode="native",enable_multi_hop=False)
                end=int(core.chemistry.tick)
                checked=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True)
                raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=50257);raw.update(checked)
            req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before,"same actual native owner/W/clock restored")
            if scope is not None:
                req(scope.calls==1,"one actual native source preparation")
                req(len([e for e in geom if e["stage"]=="hmce_begin"])==1,"source witness count")
            exact=(raw["decision_ids"]==want and raw["learned_eos"] and raw["eventless_decisions"]==0 and raw["observed_output"].strip()==x["response"]) if want else None
            phys=[e for e in events if e["stage"]=="physical"]
            req([e["tick"]for e in phys]==list(range(before+1,end+1)),"actual physical capture incomplete")
            e=dict(stage="panel",tag=tag,mode=mode,key=x["key"],split=x["split"],phase=x["phase"],expected=want if want else None,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,geometry=geom,owner_after=pin,W_after=w)
            emit(e);out[x["key"]]=e
    return out

def train_wave(core,Flat,rows,Pair,wave,mode,atlas,all_sources,emit,nr,guard):
    scope=ar.PositionScope(core.spiking_language_loop,"stock_observe")
    geom=[]
    def observed(r):emit(dict(r,hmce_mode=mode))
    def geometric(r):geom.append(r);emit(dict(r,wave=wave,hmce_mode=mode))
    # Owner-bound geometry is installed *before* existing stock query / CA3
    # writer observer. Observer sees stock input and the actual resulting pole;
    # our independent receipt records the vector actually delivered to cleanup.
    with na.NativeScope(core,atlas,mode,all_sources,geometric,training=True).scope()as sense:
        with a2917.observe_training(core,Flat,"stock",rows,wave,observed,nr,guard):
            t=ar.train(core,Pair,rows,wave,scope,observed,guard)
    req(sense.calls==len(rows),"actual geometry source schedule complete")
    req(len([x for x in geom if x["stage"]=="hmce_begin"])==len(rows),"all literal-source provenance captured")
    req(t["scored"]==sum(x["scored"]for x in scope.rows),"native actual scored receipts")
    d=dict(stage="dose_summary",wave=wave,mode=mode,lessons=len(rows),physical_ticks=t["physical_ticks"],scored=t["scored"],eventless=t["eventless"],
           W_applied=sum(float(r["w_applied"])for r in scope.rows),mesh_encoder_applied=sum(float(r["actual_applied_norm"])for r in scope.rows),
           temporal_applied=sum(float(r["temporal_applied"])for r in scope.rows),mesh_applied=sum(float(r["mesh_applied"])for r in scope.rows),
           geometry_cleanup=len([r for r in geom if r["stage"]=="hmce_cleanup"]))
    emit(d)
    return d

def summary(panel):
    res={}
    for split in ("train","heldout","negative"):
        rows=[r for r in panel.values() if r["split"]==split]
        res[split]=dict(n=len(rows),exact=sum(r["exact"] is True for r in rows),
            first_correct=sum(r["expected"] is not None and r["ranks"] and r["ranks"][0]["eventful"] and r["ranks"][0]["winner"]==r["expected"][0] for r in rows),
            first_eventful=sum(bool(r["ranks"] and r["ranks"][0]["eventful"]) for r in rows),
            learned_eos=sum(bool(r["actual"]["learned_eos"])for r in rows),
            free_ticks=sum(r["actual"]["physical_ticks"]for r in rows))
    return res

def run(a,emit):
    req(all(sha(Path(m.__file__).read_bytes())==pin for m,pin in PINS.items()),"unreviewed exact source helpers")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=ar.source(a.repo,a.assets)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic();req(ar.available()>=3145728,"resource start")
    def guard():req(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and ar.available()>=1572864,"bounded disposable native owner")
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        all_sources=sp.sources("A")+sp.sources("B")+sp.negatives()
        rows=freeze(core,all_sources)
        phase={p:[r for r in rows if r["phase"]==p]for p in sp.FACETS}
        negatives=[r for r in rows if r["split"]=="negative"]
        # Freeze exact runtime state after token/cache acquisition, before any
        # physical training or intervention. Same-owner comparison, no process
        # hash parity to historical numpy versions claimed.
        state=core.export_runtime_state();pin=nr.digest(core);w0=nr.data_sha256(core.spiking_language_loop.w_projector)
        tr=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
        def restore():
            core.load_runtime_state(state,remove_missing_attributes=True)
            torch.set_rng_state(tr);random.setstate(py);np.random.set_state(npr)
            req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w0 and core.chemistry.tick==0,"exact pristine native owner restore")
        emit(dict(stage="start",seed=a.seed,runtime=ar.RUNTIME,owner=pin,W=w0,mode_list=a.modes,orders=a.orders,mechanical=a.mechanical,phase_limit=a.phase_limit,native_dim=64,vocabulary=50257,numpy=np.__version__,torch=torch.__version__,sources=[dict(source=s.source_id,raw_sha=s.digest,raw=s.prompt,split=s.split,phase=s.phase,template=s.template)for s in all_sources],cases=rows,parser_scope="literal_source_grammar_not_autonomous_semantics",geometry_exposure="first-phase fit/cal only; frozen through B"))
        # Stock wrapper-off/stock passthrough parity independent of acquisition.
        two=phase["A"][:2]
        p0=panel(core,two,ids,nr,observe,GenerationCase,score_raw,"stock-bare","stock",None,all_sources,emit,guard,scope_enabled=False)
        p1=panel(core,two,ids,nr,observe,GenerationCase,score_raw,"stock-wrapped","stock",None,all_sources,emit,guard)
        req(all(all(p0[k][f]==p1[k][f]for f in ("actual","ranks","receipts","events","owner_after","W_after"))for k in p0),"stock wrapper changed actual native path")
        emit(dict(stage="stock_off_parity",status="PASS",cases=2))
        restore()
        outcomes=[]
        for order in a.orders:
            first,second=order
            atlas,atlas_receipts=na.make_atlas(first,seed=a.seed)
            emit(dict(stage="atlas_fit",order=order,first_phase=first,**atlas_receipts))
            for mode in a.modes:
                guard();restore();emit(dict(stage="arm_start",mode=mode,order=order,owner=nr.digest(core),clock=int(core.chemistry.tick)))
                log=lambda r:emit(dict(r,arm=mode,order=order))
                def select(p):
                    if not a.mechanical:return phase[p]
                    trn=phase[p][:16];held=phase[p][16:]
                    return [trn[i]for i in(0,3,8,11)]+[held[i]for i in(0,3,4,7)]
                before=panel(core,select(first),ids,nr,observe,GenerationCase,score_raw,"pre-first",mode,atlas,all_sources,log,guard)
                dose=[];waves=1 if a.mechanical else a.waves
                for j in range(1,waves+1):
                    schedule=([phase[first][i]for i in(0,3,8,11)] if a.mechanical else sp.schedule(phase[first],j,repeats=a.repeats))
                    dose.append(train_wave(core,Flat,schedule,Pair,j,mode,atlas,all_sources,log,nr,guard))
                post=panel(core,select(first),ids,nr,observe,GenerationCase,score_raw,"post-first",mode,atlas,all_sources,log,guard)
                strict=not a.mechanical and all(x["exact"] is True for x in post.values())
                before_second=None;after_first=None;after_second=None
                if a.phase_limit==2 and not a.mechanical and (strict or a.diagnostic_continue):
                    before_second=panel(core,select(second),ids,nr,observe,GenerationCase,score_raw,"pre-second",mode,atlas,all_sources,log,guard)
                    for j in range(1,waves+1):
                        dose.append(train_wave(core,Flat,sp.schedule(phase[second],j,repeats=a.repeats),Pair,j+waves,mode,atlas,all_sources,log,nr,guard))
                    after_first=panel(core,select(first),ids,nr,observe,GenerationCase,score_raw,"retention-first",mode,atlas,all_sources,log,guard)
                    after_second=panel(core,select(second),ids,nr,observe,GenerationCase,score_raw,"post-second",mode,atlas,all_sources,log,guard)
                neg=panel(core,negatives,ids,nr,observe,GenerationCase,score_raw,"negative",mode,atlas,all_sources,log,guard)
                out=dict(mode=mode,order=order,strict_first_acquired=strict,second_started=after_second is not None,
                         acquisition_claim_eligible=bool(strict),semantic_parser_claim=False,mechanical=a.mechanical,
                         pre_first=summary(before),post_first=summary(post),
                         pre_second=summary(before_second)if before_second else None,
                         retention=summary(after_first)if after_first else None,
                         post_second=summary(after_second)if after_second else None,
                         negative=summary(neg),dose=dose,final_owner=nr.digest(core),clock=int(core.chemistry.tick),release_permitted=False)
                emit(dict(stage="arm_terminal",status="COMPLETE",**out));outcomes.append(out)
                restore();emit(dict(stage="arm_restored",mode=mode,order=order,owner=nr.digest(core),clock=int(core.chemistry.tick),W=w0))
        emit(dict(stage="terminal",status="MECHANICAL_COMPLETE"if a.mechanical else"COMPLETE",outcomes=outcomes,owner=nr.digest(core),release_permitted=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))
    finally:core.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--modes",nargs="+",choices=na.MODES,default=["stock"])
    p.add_argument("--orders",nargs="+",choices=["AB","BA"],default=["AB"])
    p.add_argument("--seed",type=int,choices=[3371,3389],default=3371)
    p.add_argument("--waves",type=int,choices=[1,2,3],default=3)
    p.add_argument("--repeats",type=int,choices=[1,2],default=2)
    p.add_argument("--phase-limit",type=int,choices=[1,2],default=1)
    p.add_argument("--seconds",type=int,default=1500)
    p.add_argument("--mechanical",action="store_true")
    p.add_argument("--diagnostic-continue",action="store_true")
    a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    req(not a.out.exists(),"unique output")
    req(len(set(a.modes))==len(a.modes) and len(set(a.orders))==len(a.orders),"unique arms/orders")
    written=0
    with a.out.open("x")as f:
        def emit(r):
            nonlocal written
            l=json.dumps(r,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n";written+=len(l)
            req(written<=700*1024**2,"evidence size bound")
            f.write(l);f.flush()
        try:run(a,emit)
        except BaseException as e:
            emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
