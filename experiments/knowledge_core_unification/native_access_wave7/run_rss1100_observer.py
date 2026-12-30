"""Actual small Flat A4 source-qualified read-only early vs always-cap pilot."""
import argparse,contextlib,hashlib,importlib.util,json,random,resource,shutil,tempfile,time
from pathlib import Path
import numpy as np
import torch
from native_tick_access import Window,count_frame,req,MODES
SEED=2959;SHAPE=(2,128);RSS=1100000;SECONDS=900;START=4700000;FLOOR=1536000
PINS={'experiments/knowledge_core_unification/purple_context_v19/run.py':'4c6f37368e6428182309d61711d42f951a6c93b9e7a40756b666f73e03901cb6','experiments/knowledge_core_unification/purple_context_v42/run.py':'900a7a882952c441898a8b6c04a3fed4be78a1a662cd75962840568f40e5c390','experiments/knowledge_core_unification/purple_context_v45/run.py':'727b359fb64f1eb95e5f53cac6b6ea0c16a0cfcdd048b8a3d64cbb72353e4f82','experiments/knowledge_core_unification/purple_context_v46/run.py':'80aa62775c2f0fa67c19e2960290acb66ed0256f1883ccdf970644e51523ca43','experiments/knowledge_core_unification/relation_native/relation_preflight.py':'db7b49e239ff9d3be2f24722520b404ceed3b710e6c636c2365d98c4a28f8b61','ziwago/organism/integrated.py':'41af6a017496758433a9c3aa48c3e4448032c9a16de2d41e1c3c8a68d23b5575','ziwago/organism/flat.py':'65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_p46(repo):
    req(all(sha(repo/f)==h for f,h in PINS.items()),'exact prior native/research sources');p=repo/'experiments/knowledge_core_unification/purple_context_v46/run.py';s=importlib.util.spec_from_file_location('p46_native_access',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def compare(x,y):
    # same full native output, rank/physical/source receipts, not only exact flags
    return all(x[k]==y[k]for k in ('key','actual','ranks','scoped','clock','owner','exact'))

def evaluate(p46,core,Flat,rows,writer,query,nr,observe,GenerationCase,score_raw,tag,guard,targets,policy):
    p19=p46.p19;calls=[];orig=core._present_language_window;gen=core.pure_neural_generate_response;life=core.life
    def generation(*args,**kwargs):calls.append([]);return gen(*args,**kwargs)
    def language(*args,**kwargs):
        req(bool(calls)and kwargs.get('cortical_learning')is False and kwargs.get('extra_windows')==0,'actual native inference/no recovery window')
        start=int(core.chemistry.tick);w=Window(core,policy,start);route=[];tick=life.tick
        def physical(owner,*pa,**pk):
            guard();req(owner is core,'actual Flat owner tick')
            before=int(core.chemistry.tick);state=p46.evidence_state(core,writer,query);d=w.next(core,before,state)
            if d.cap==4:
                with p46.p42.cap_scope(core,4.):out=tick(owner,*pa,**pk)
            else:out=tick(owner,*pa,**pk)
            end=int(core.chemistry.tick);frames=tuple(getattr(out,'zone_event_frames',()));req(len(frames)==1 and end==before+1,'exact single physical native frame')
            n,f,active=count_frame(frames[0],core,end);w.record(d,end,n,f);route.append(active);guard();return out
        with p19.ar.hook(life,'tick',physical):out=orig(*args,**kwargs)
        ledger=w.finish();frames=tuple(getattr(out,'zone_event_frames',()));req(len(frames)==4 and [f.tick_id for f in frames]==[z['tick']for z in ledger]and int(core.chemistry.tick)-start==4,'actual full decoder window receipt join')
        calls[-1].append(dict(ticks=ledger,active=route));return out
    with contextlib.ExitStack()as stack:
        stack.enter_context(p19.ar.hook(core,'pure_neural_generate_response',generation));stack.enter_context(p19.ar.hook(core,'_present_language_window',language))
        data=p19.assay(core,Flat,rows,writer,query,'context',nr,observe,GenerationCase,score_raw,tag,guard,targets,0,False)
    req(len(calls)==len(data) and all(len(a)==len(z['ranks'])for a,z in zip(calls,data)),'actual decoder positions/window ledger join')
    return data,calls

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--repo',type=Path,required=True);cli.add_argument('--assets',type=Path,required=True);cli.add_argument('--out',type=Path,required=True);a=cli.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),'unique output')
    start=time.monotonic();p46=load_p46(a.repo);p19=p46.p19;pf=p19.pf;ar=p19.ar;orig=p19.orig;rp=p19.rp
    def emit(stage,**kw):
        row=dict(stage=stage,elapsed=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**kw)
        with a.out.open('a')as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        print(stage,row['rss_kib'],round(row['elapsed'],2),flush=True)
    def guard():req(time.monotonic()-start<SECONDS and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=RSS and ar.available()>=FLOOR,'resource stop')
    req(ar.available()>=START,'shared memory start floor');_,Flat,Pair,GenerationCase,score_raw,nr,observe=ar.source(a.repo,a.assets)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    emit('start',seed=SEED,shape=SHAPE,runtime=ar.RUNTIME,source_pins=PINS,scope='mechanical only')
    with tempfile.TemporaryDirectory(prefix='p48-native-owner-')as tmp:
        dst=Path(tmp)/'data/gpt2';dst.mkdir(parents=True)
        for f in ar.ASSETS:shutil.copyfile(a.assets/'data/gpt2'/f,dst/f)
        core=Flat(root=Path(tmp),workers=1,cpu_threads=1,seed=SEED,cortical_shape=SHAPE,speech_representation='coincidence',collect_telemetry=False);writer=None
        try:
            guard();emit('constructed',clock=int(core.chemistry.tick));core.spiking_language_loop.ensure_tokens(list(range(50257)));nr.check_vocab(core,list(range(50257)));guard()
            core.life.cfg.language_full_window=True;core.life.cfg.validate_controls();req(core.life.cfg.ticks_per_token==4,'actual full window')
            events=rp.source_panel();facts=rp.observed_facts();rows=pf.freeze(core,events,facts);mapping={r['key']:r for r in rows};targets={r['key']:list(r['response_ids'])+[ar.EOS]if r['response']is not None else[]for r in rows}
            pristine=nr.digest(core);writer=pf.rw.RelationWriter(core,events,facts);query=pf.rq.RelationQuery(core,writer,'context',lambda _:None)
            req(core.chemistry.tick==0,'fresh owner');emit('pristine',owner=pristine,train=list(pf.TRAIN),held=list(pf.HELD),negative=list(pf.NEGATIVE))
            def train_receipt(z):
                # Preserve actual verified compact receipt, no score-array payload in this log.
                r=p19.compact(z,targets)
                with a.out.open('a')as f:f.write(json.dumps(dict(stage='training_receipt',receipt=r),separators=(',',':'),allow_nan=False)+'\n')
                guard()
            result=orig.train_wave(core,Flat,[mapping[k]for k in pf.TRAIN],Pair,1,'context',writer,query,train_receipt,nr,guard)
            req(result['physical_ticks']==40 and core.chemistry.tick==40,'actual A4 clock');counts=writer.fact_bank.counts();emit('A4',result=result,rows=len(writer.rows),captures=counts,index=writer.index.counts(),owner=nr.digest(core));guard()
            req(len(writer.rows)==2 and counts['events']==counts['facts']==4 and not counts['quarantined'],'actual mechanical typed rows and observed edge gate')
            pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);clock=int(core.chemistry.tick)
            subset=[mapping[k]for k in (pf.TRAIN[0],pf.TRAIN[1],pf.NEGATIVE[0])]
            off=p19.assay(core,Flat,subset,writer,query,'context',nr,observe,GenerationCase,score_raw,'off_reference',guard,targets,0,False)
            same,off_ledger=evaluate(p46,core,Flat,subset,writer,query,nr,observe,GenerationCase,score_raw,'stock_observed',guard,targets,'stock')
            req(all(compare(x,y)for x,y in zip(off,same)),'stock observer exact parity');emit('stock_observer_parity',cases=len(off),ledger=off_ledger,owner=pin)
            all_rows=[mapping[k]for k in pf.TRAIN+pf.HELD+pf.NEGATIVE];results={};ledgers={}
            for policy in MODES:
                out,ledger=evaluate(p46,core,Flat,all_rows,writer,query,nr,observe,GenerationCase,score_raw,policy,guard,targets,policy)
                req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==clock,'exact same owner W/clock after full panel');results[policy]=out;ledgers[policy]=ledger
                emit('panel',policy=policy,rows=out,ledger=ledger,owner=pin)
            for idx,k in enumerate(pf.TRAIN+pf.HELD+pf.NEGATIVE):
                if k in pf.NEGATIVE:
                    for policy in MODES[1:]:req(all(z['cap']==20 for t in ledgers[policy][idx]for z in t['ticks'])and compare(results['stock'][idx],results[policy][idx]),'unsupported source exact stock/no cap')
            # Revocation of the current held input occurrence; all policies must default exactly.
            sid=pf.HELD[0];rec=writer.receipts[sid][1];writer.registry.revoke(rec.occurrence_id);rev={}
            for policy in MODES:
                out,ledger=evaluate(p46,core,Flat,[mapping[sid]],writer,query,nr,observe,GenerationCase,score_raw,'revoked_input_'+policy,guard,targets,policy)
                req(all(z['cap']==20 for t in ledger[0]for z in t['ticks']),'revoked input fast gate');rev[policy]=(out,ledger)
            req(all(compare(rev['stock'][0][0],rev[p][0][0])for p in MODES[1:]),'revoked input exact native stock');emit('revoked_input',source=sid,panels=rev)
            # Revocation of independent fact source, keeping genuine current input.
            fr=writer.fact_registry.sources;rs=[r for r in fr._occ.values()if r.source_id=='fact-north archive-0-0'];req(len(rs)==3,'fixed independent fact source');fr.revoke(rs[0].occurrence_id);rev={};sid=pf.TRAIN[0]
            for policy in MODES:
                out,ledger=evaluate(p46,core,Flat,[mapping[sid]],writer,query,nr,observe,GenerationCase,score_raw,'revoked_fact_'+policy,guard,targets,policy)
                req(all(z['cap']==20 for t in ledger[0]for z in t['ticks']),'revoked fact fast gate');rev[policy]=(out,ledger)
            req(all(compare(rev['stock'][0][0],rev[p][0][0])for p in MODES[1:]),'revoked fact exact stock');emit('revoked_fact',source=sid,panels=rev)
            req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==clock,'terminal same native owner W/clock');emit('terminal',status='MECHANICAL_COMPLETE_AUDIT_PENDING',owner=pin,clock=clock,release=False)
        except BaseException as e:
            emit('abort',reason=type(e).__name__+': '+str(e));raise
        finally:
            if writer is not None:writer.close()
            core.close()
if __name__=='__main__':main()
