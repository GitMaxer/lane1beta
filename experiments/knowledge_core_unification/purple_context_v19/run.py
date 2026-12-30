"""Actual common native relational A72 crossover; compact local receipt ledger."""
import argparse,base64,contextlib,hashlib,json,random,resource,shutil,tempfile,time
from pathlib import Path
import numpy as np
import torch
import relation_preflight as pf
import ziwago.cortex.spiking_language as sl
from credit import NativeCredit,MODES,req
rp=pf.rp;orig=pf.orig;ar=orig.ar
SEEDS=(2963,2971);ROUTES=("off","sham","context","fact")

def compact(e,targets):
    # Every actual native score array is verified locally prior to discarding bytes.
    if e.get("stage")=="relation_token_result":
        b=base64.b64decode(e["score_f32_b64"],validate=True)
        a=np.frombuffer(b,dtype=np.float32)
        req(a.shape==(50257,)and np.isfinite(a).all() and hashlib.sha256(b).hexdigest()==e["score_f32_sha256"]and int(a.argmax())==e["raw_winner"],"actual score vector")
        row={k:v for k,v in e.items()if k!="score_f32_b64"}
        t=targets.get(e["source"]);p=e["pos"]
        row["teacher_rank"]=int((a>a[t[p]]).sum())+1 if t is not None and p<len(t) and list(t[:p])==e["prefix"] else None
        return row
    return e

def assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery=0,release=False):
    origin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick)
    side=writer._digest_rows();counts=writer.fact_bank.counts();lookup=writer.index.counts()
    out=[]
    with nr.ExternalEvaluationBackupCache()as ca:
        for x in rows:
            guard();expected=targets[x["key"]];qevents=[];sham=[]
            ref=GenerationCase(x["key"],x["key"],x["prompt"],(x["response"]or "diagnostic-only",));obs_mode=mode
            if query is not None:query.emit=lambda r:qevents.append(compact(r,targets))
            try:
                with core.evaluation_context(strict_content=True,external_backup_cache=ca):
                    with orig.mode_scope(core,Flat,obs_mode,query,sham)as clone,orig.cap.observe_source(core,"stock")as events,observe(core,expected,range(50257),recovery)as(ranks,receipts):
                        g=core.pure_neural_generate_response(x["prompt"],max_tokens=3,use_ngrams=False,enable_multi_hop=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=recovery,release_adaptation=release,query_preparation_mode="native")
                    end=int(core.chemistry.tick)
                    checked=nr.verify_recovered_rollout(core,ref,g,receipts,start_tick=tick,end_tick=end,max_tokens=3,recovery=recovery,release=release)
                    raw=score_raw(ref,g,eos_token_id=ar.EOS,physical_ticks=end-tick,max_tokens=3,expected_vocab_count=50257);raw.update(checked)
                req(nr.digest(core)==origin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,"exact restored actual owner/W/clock")
                req(writer._digest_rows()==side and writer.fact_bank.counts()==counts and writer.index.counts()==lookup and (query is None or query.lease is None),"exact preserved native source/fact owner")
                phys=[z for z in events if z["stage"]=="physical"]
                req([z["tick"]for z in phys]==list(range(tick+1,end+1)),"actual whole call native ticks")
                exact=(raw["decision_ids"]==expected and raw["learned_eos"]and raw["eventless_decisions"]==0 and raw["observed_output"].strip()==x["response"])if expected else None
                ranks=[{k:v for k,v in z.items()if k!="score_f32_b64"}for z in ranks]
                scopes=[z for z in qevents if z["stage"]=="relation_apical"]
                results=[z for z in qevents if z["stage"]=="relation_token_result"]
                if query is not None:
                    req(len(results)==len(ranks),"actual native full decoder receipt join")
                    for a,b in zip(results,ranks):
                        req(a["pos"]==b["position"] and a["score_f32_sha256"]==b["score_f32_sha256"],"native independently observed score/position")
                    req(all(z["onset_target_injected"]is False for z in scopes),"no target sensory injection")
                out.append(dict(key=x["key"],split=x["split"],role=x["source_role"],exact=exact,actual=raw,ranks=ranks,scoped=qevents,clock=end-tick,owner=origin,clone=clone))
            finally:
                if query is not None:query.emit=lambda z:None
    print(tag,mode,"exact",sum(z["exact"]is True for z in out),"/",len(out),"first",sum(bool(z["ranks"])and z["ranks"][0]["eventful"] for z in out),"ticks",sum(z["clock"]for z in out),flush=True)
    return out

def train_wave(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets):
    scope=ar.PositionScope(core.spiking_language_loop,"stock_observe")
    traces=[];rec=[];credit_start=len(credit.records);start=int(core.chemistry.tick)
    def observed(r):
        r=compact(r,targets)
        if r.get("stage")=="relation_native_trace":traces.append(r)
        # Exact common training observer validates detailed raw chronology inside.
        rec.append(r)
    query.emit=observed;credit.begin_wave(scope)
    with contextlib.ExitStack()as stack:
        stack.enter_context(writer.batch_scope(core,[x["key"]for x in rows],observed))
        stack.enter_context(query.scope(training=True))
        stack.enter_context(orig.a2917.observe_training(core,Flat,"primary3",rows,wave,observed,nr,guard))
        stack.enter_context(ar.hook(sl,"_update_projector",credit.call))
        result=ar.train(core,Pair,rows,wave,scope,observed,guard)
    req(result["physical_ticks"]==10*len(rows)==int(core.chemistry.tick)-start,"actual fixed native full-window train clock")
    req(len(traces)==len(rows) and len(credit.records)-credit_start==result["scored"],"exact witnessed native trace and actual native projector receipts")
    # Common actual trace payload evidence, never teach a held record.
    for z,x in zip(traces,rows):
        req(z["source"]==x["key"] and z["actual_training_target_ids"]==targets[x["key"]],"true actual captured trace teacher")
    committed=credit.finish_wave(traces)
    row=dict(wave=wave,actual=result,traces=traces,credit=credit.records[credit_start:],bank=committed,records=rec,source_rows=len(writer.rows),fact_counts=writer.fact_bank.counts())
    emit(row)
    print("wave",wave,"scored",result["scored"],"rows",len(writer.rows),"facts",writer.fact_bank.counts(),"credit",committed,flush=True)
    return row

def run(a):
    req(all(pf.sha(Path(m.__file__).read_bytes())==h for m,h in(pf.PINS|orig.PINS|pf.rq.PINS|pf.rw.PINS).items()),"exact common source")
    _,Flat,Pair,GenerationCase,score_raw,nr,observe=ar.source(a.repo,a.assets)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    def guard():req(time.monotonic()-start<a.seconds and ar.available()>=1200000,"bounded experimental owner")
    with tempfile.TemporaryDirectory(prefix="purple-p19-")as tmp:
        dst=Path(tmp)/"data/gpt2";dst.mkdir(parents=True)
        for f in ar.ASSETS:shutil.copyfile(a.assets/"data/gpt2"/f,dst/f)
        core=Flat(root=Path(tmp),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
        writer=None;credit=None
        try:
            core.spiking_language_loop.ensure_tokens(list(range(50257)));nr.check_vocab(core,list(range(50257)))
            core.life.cfg.language_full_window=True;core.life.cfg.validate_controls();req(core.life.cfg.ticks_per_token==4,"full four-tick window")
            events=rp.source_panel();facts=rp.observed_facts();rows=pf.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
            targets={r["key"]:list(r["response_ids"])+[ar.EOS]if r["response"]is not None else[] for r in rows}
            held=[x for x in rows if x["split"]in("held_wrapper","held_inverse_combo")];negative=[x for x in rows if x["split"]=="negative"]
            req(len(held)==16 and len(negative)==6,"frozen relation inventory")
            pristine=nr.digest(core);writer=pf.rw.RelationWriter(core,events,facts);query=pf.rq.RelationQuery(core,writer,a.route,lambda r:None)
            credit=NativeCredit(core,writer,query,a.credit)
            def eval_rows(rows,tag,mode=None,use_query=True,recovery=0):
                return assay(core,Flat,rows,writer,query if use_query else None,mode or a.route,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery)
            anchor=eval_rows(held[:2],"pristine-stock","stock",False)
            pre=eval_rows(held,"initial")
            req(nr.digest(core)==pristine and core.chemistry.tick==0 and not writer.rows,"exact no learned state")
            strict_pre=all(z["exact"]is False and z["ranks"]and z["ranks"][0]["eventful"]for z in pre)
            stages={"initial_stock":anchor,"initial":pre};waves=[]
            def save_wave(z):
                # Write local receipt checkpoint after actual verified complete wave.
                path=a.out.with_suffix(".waves.jsonl")
                with path.open("a")as f:f.write(json.dumps(z,allow_nan=False,separators=(",",":"))+"\n")
            for wave in range(1,a.waves+1):
                guard();schedule=[mapping[q.source_id]for q in rp.native_schedule(events,wave)]
                w=train_wave(core,Flat,schedule,Pair,wave,writer,query,credit,save_wave,nr,guard,targets);waves.append({k:v for k,v in w.items()if k!="records"})
                req(w["fact_counts"]["events"]==24*wave and w["fact_counts"]["facts"]==12 and w["source_rows"]==8 and not w["fact_counts"]["quarantined"],"actual stable rows/unique relational cells and repeated captures")
                if wave==a.waves or a.eval_each:
                    stages["A"+str(wave)]=eval_rows(held,"A"+str(wave))
            stages["negative"]=eval_rows(negative,"negative")
            for z in stages["negative"]:
                req(not any(t["stage"]=="relation_apical"and t["trace_status"]=="unique"for t in z["scoped"]),"negative actual trace authority")
            final="A"+str(a.waves)
            if a.recovery:stages["recover"]=eval_rows(held,"cap1",recovery=1)
            return dict(seed=a.seed,route=a.route,credit=a.credit,pristine=pristine,strict_initial=strict_pre,waves=waves,panels=stages,full_schedule=a.waves==3,wall=time.monotonic()-start,release=False)
        finally:
            if credit is not None:credit.bank.close()
            if writer is not None:writer.close()
            core.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--route",choices=ROUTES,required=True);p.add_argument("--credit",choices=MODES,required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--waves",type=int,choices=(1,2,3),default=3);p.add_argument("--seconds",type=int,default=1500);p.add_argument("--eval-each",action="store_true");p.add_argument("--recovery",action="store_true");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve()
    d=run(a);a.out.write_text(json.dumps(d,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.route,a.credit,flush=True)
