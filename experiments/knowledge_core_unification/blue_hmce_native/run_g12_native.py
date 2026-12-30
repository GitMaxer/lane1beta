#!/usr/bin/env python3
"""G12 actual native hidden-facet continual admission trial; no external decoder.

Five prospectively declared arms, one pristine physical owner per seed and
exact rollback. Real training, all physical ticks, full vocab + learned EOS.
Both output codebooks absent from observed source. Strict first acquisition
and conditional actual old-answer retention separately. No production release.
"""
from __future__ import annotations
import argparse,contextlib,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as rn
import full_wave_physical as phy
from g12_source_panel import inventory,teacher,category,schedule,key,deranged_routes
from g12_precleanup_admission import ARMS,ScopedGate,source_scope,METHOD_SHA

EOS=50256

def req(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()

def freeze(core,ss):
    rows=[]
    for s in ss:
        response=teacher(s);ids=tuple(core.encode_text(s.prompt));out=tuple(core.encode_text(response))if response is not None else()
        req(ids and EOS not in ids and (response is None or len(out)==1 and out[0]not in ids and EOS!=out[0] and response.encode()not in s.raw and core.decode_tokens(list(out)).strip()==response),'actual native hidden single BPE task')
        rows.append(dict(key=s.source_id,prompt=s.prompt,prompt_ids=ids,response=response,response_ids=out,phase=s.phase,split=s.split,category=category(s),template=s.template,raw_sha=s.digest,route_key=repr(key(s))))
    req(len(rows)==72 and len({x['prompt_ids']for x in rows})==72,'exact independent source prompts')
    frozen={x['source_id']:x for x in json.loads(Path(__file__).with_name('G12_SOURCE_PROTOCOL.json').read_text())['rows']}
    req(set(frozen)=={x['key']for x in rows} and all(x['raw_sha']==frozen[x['key']]['raw_sha']and list(x['prompt_ids'])==frozen[x['key']]['bpe']['ids']for x in rows),'actual native BPE parity to frozen public source protocol')
    return rows

def panel(core,Flat,rows,ids,nr,observe,GenerationCase,score_raw,tag,gate,sources,emit,guard):
    out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);side=gate.row_digest()
    with nr.ExternalEvaluationBackupCache()as cache:
        for x in rows:
            guard();before=int(core.chemistry.tick);want=list(x['response_ids'])+[EOS]if x['response']is not None else[];ref=GenerationCase(x['key'],x['key'],x['prompt'],(x['response']or'diagnostic-only',));ge=[]
            with core.evaluation_context(external_backup_cache=cache):
                with gate.scope(),source_scope(core,Flat,sources,gate,ge.append,False),rn.cap.observe_source(core,'stock')as events,observe(core,want,ids,1)as(ranks,receipts):
                    # Route gate's actual relation_read receipts are logged by
                    # its own callback; source_scope records exact sensory path.
                    gen=core.pure_neural_generate_response(x['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
                end=int(core.chemistry.tick);checked=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True)
                raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=50257);raw.update(checked)
            req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before and gate.row_digest()==side,'exact free native owner/W/clock/route rollback')
            req(len([e for e in ge if e['stage']=='hmce_begin'])==len([e for e in ge if e['stage']=='hmce_selected'])==1,'one actual source preparation per free read')
            exact=(raw['decision_ids']==want and raw['learned_eos'] and raw['eventless_decisions']==0 and raw['observed_output'].strip()==x['response'])if want else None
            phy=[e for e in events if e['stage']=='physical'];req([e['tick']for e in phy]==list(range(before+1,end+1)),'complete actual free physical ticks')
            row=dict(stage='panel',tag=tag,key=x['key'],phase=x['phase'],split=x['split'],category=x['category'],expected=want if want else None,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,geometry=ge,owner_after=pin,W_after=w,sidecar_after=side)
            emit(row);out[x['key']]=row
    return out

def summary(out):
    cats={}
    for z in out.values():cats.setdefault(z['category'],[]).append(z)
    return {k:dict(n=len(v),exact=sum(z['exact']is True for z in v),first_correct=sum(bool(z['expected']and z['ranks']and z['ranks'][0]['eventful']and z['ranks'][0]['winner']==z['expected'][0])for z in v),eventful=sum(bool(z['ranks']and z['ranks'][0]['eventful'])for z in v),eos=sum(bool(z['actual']['learned_eos'])for z in v),ticks=sum(z['actual']['physical_ticks']for z in v))for k,v in cats.items()}

def base_train(core,Flat,rows,Pair,wave,mode,gate,sources,emit,nr,guard):
    scope=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe');ge=[];native_writes={};native_queries={}
    def log(r):ge.append(r);emit(dict(r,wave=wave))
    def obs(r):
        if r['stage']=='ca3_write':native_writes[r['lesson']]=r
        elif r['stage']=='train_query':native_queries[r['lesson']]=r
        emit(dict(r,wave=wave,g12_mode=mode))
    original_emit=gate.emit;original_ad_emit=gate.admission.emit;gate.emit=log;gate.admission.emit=log
    try:
        with gate.scope([x['key']for x in rows]),source_scope(core,Flat,sources,gate,log,True),rn.a2917.observe_training(core,Flat,'stock',rows,wave,obs,nr,guard):
            t=rn.ar.train(core,Pair,rows,wave,scope,obs,guard)
    finally:gate.emit=original_emit;gate.admission.emit=original_ad_emit
    req(t['physical_ticks']==10*len(rows)and t['scored']==sum(x['scored']for x in scope.rows),'actual native wave ticks/scored')
    beg=[x for x in ge if x['stage']=='hmce_begin'];sel=[x for x in ge if x['stage']=='hmce_selected'];adm=[x for x in ge if x['stage']=='g12_admission'];written=[x for x in ge if x['stage']=='relation_write'];trace=[x for x in ge if x['stage']=='relation_trace']
    req(len(beg)==len(sel)==len(written)==len(trace)==len(native_writes)==len(native_queries)==len(rows),'complete actual source+read+writer+trace schedule')
    req([x['source']for x in beg]==[x['source']for x in sel]==[x['source']for x in written]==[x['source']for x in rows_as_source(rows)],'same source order')
    # Actual new cue must survive unchanged to native selected query and
    # then real normalized writer. Native original observer separately joins
    # decoder-memory normalized q to actual write; record both hashes here.
    ai=0;map_events=[];pending=None
    for e in ge:
        if e['stage']=='hmce_begin':pending=None
        elif e['stage']=='g12_admission':pending=e
        elif e['stage']=='hmce_selected':
            if pending is not None:
                req(pending['normalized_candidate']['sha256']==e['selected_query']['sha256'],'selected native cue equals actual precleanup admission')
                # native writer receives F.normalize(memory query) (may differ
                # by float32 normalization roundoff). Hash exact calculation.
                import base64,torch
                v=torch.from_numpy(np.frombuffer(base64.b64decode(e['selected_query']['b64']),np.float32).copy());w= torch.nn.functional.normalize(v,dim=0)
                map_events.append((ai,pending['source'],sha(w.numpy().tobytes()),pending['normalized_candidate']['sha256'],w.numpy().copy()))
            ai+=1
    for i,source,wsha,vsha,wvec in map_events:
        from audit_native_v3 import unpack
        actual=native_writes[i];query=native_queries[i];err=float(np.max(np.abs(unpack(actual['q'])-wvec)))
        req(written[i]['source']==source==actual['key']==query['key'] and written[i]['query_sha']==actual['q']['sha256'] and query['q']['sha256']==vsha and err<2e-7 and written[i]['row']==actual['selected'],'actual selected precleanup admission joined to true native writer q')
        emit(dict(stage='g12_admission_writer_join',wave=wave,source=source,lesson=i,selected_q_sha=vsha,normalized_q_sha=wsha,actual_writer_q_sha=written[i]['query_sha'],normalization_max_abs=err,actual_written_row=written[i]['row'],new=written[i]['new']))
    d=dict(stage='dose_summary',wave=wave,mode=mode,lessons=len(rows),physical_ticks=t['physical_ticks'],scored=t['scored'],eventless=t['eventless'],W_applied=sum(float(r['w_applied'])for r in scope.rows),mesh_encoder_applied=sum(float(r['actual_applied_norm'])for r in scope.rows),temporal_applied=sum(float(r['temporal_applied'])for r in scope.rows),mesh_applied=sum(float(r['mesh_applied'])for r in scope.rows),actual_admissions=len(adm),actual_admission_writer_joins=len(map_events),new_rows=sum(x['new']for x in written),trace_statuses=[x['status']for x in trace],sidecar=gate.row_digest());emit(d);return d

def rows_as_source(rows):return [dict(source=x['key'])for x in rows]

def train_wave(core,Flat,rows,Pair,wave,mode,gate,sources,emit,nr,guard):
    # Reuse the previously qualified exact full-physical observer without
    # altering any frozen source on disk. Local process-only function scope.
    old=phy.ORIGINAL_TRAIN;phy.ORIGINAL_TRAIN=base_train
    try:return phy.train_wave(core,Flat,rows,Pair,wave,mode,gate,sources,emit,nr,guard)
    finally:phy.ORIGINAL_TRAIN=old

def parity(a,b):
    req(set(a)==set(b),'pristine stock parity cohort')
    def clean(x):return [{k:v for k,v in z.items()if k!='caller'}for z in x['events']]
    for k in a:
        req(all(a[k][z]==b[k][z]for z in ('actual','ranks','receipts','owner_after','W_after','sidecar_after'))and clean(a[k])==clean(b[k]),'stock vs no-admission scoped native clone actual parity')

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--seed',type=int,default=3571);p.add_argument('--orders',nargs='+',choices=['AB','BA'],default=['AB']);p.add_argument('--waves',type=int,choices=[1,2,3],default=3);p.add_argument('--seconds',type=int,default=9500);p.add_argument('--evidence-gib',type=float,default=1.4);p.add_argument('--mechanical',action='store_true');a=p.parse_args()
    req(not a.out.exists()and len(set(a.orders))==len(a.orders)and 0<a.evidence_gib<=2.8 and a.seconds>0,'unique bounded actual run')
    root=Path(__file__).resolve().parent;pins=json.loads((root/'G12_SOURCE_PINS.json').read_text());req(all(sha((root/k).read_bytes())==v for k,v in pins.items()),'frozen exact G12 sources')
    req(all(sha(Path(m.__file__).read_bytes())==v for m,v in rn.PINS.items()),'exact native observer versions')
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);start=time.monotonic()
    def guard():req(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=3145728 and rn.ar.available()>=1572864,'native G12 bounded owner/time/RSS')
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        ss=inventory('A')+inventory('B');rows=freeze(core,ss);phase={p:[x for x in rows if x['phase']==p]for p in ('A','B')};snap=core.export_runtime_state();owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);tr=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tr);random.setstate(py);np.random.set_state(npr);req(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==0,'same pristine owner/W/clock restore')
        with a.out.open('x')as file:
            count=0
            def emit(r):
                nonlocal count
                line=json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n';count+=len(line);req(count<=a.evidence_gib*1024**3,'actual evidence byte guard');file.write(line);file.flush()
            try:
                emit(dict(stage='start',seed=a.seed,runtime=rn.ar.RUNTIME,owner=owner,W=W,cases=rows,arms=ARMS,orders=a.orders,waves=a.waves,mechanical=a.mechanical,source_pins=pins,method_sha=METHOD_SHA,sham_routes={x:repr(y)for x,y in deranged_routes(ss,a.seed).items()},strict_acquisition_required=32))
                outs=[]
                for arm in ('stock','precleanup_only'):
                    restore();log=lambda r:emit(dict(r,parity_arm=arm));g=ScopedGate(core,ss,arm,log,seed=a.seed);outs.append(panel(core,Flat,[phase['A'][0],phase['B'][7]],ids,nr,observe,GenerationCase,score_raw,'parity',g,ss,log,guard))
                parity(*outs);emit(dict(stage='stock_clone_parity',status='PASS',cases=2));restore()
                for order in a.orders:
                    first,second=order
                    for arm in ARMS:
                        guard();restore();log=lambda r:emit(dict(r,arm=arm,order=order));g=ScopedGate(core,ss,arm,log,seed=a.seed);log(dict(stage='arm_start',owner=owner,W=W,clock=0,mode=arm))
                        def select(rs):return [rs[i]for i in(0,5,16,24,32)]if a.mechanical else rs
                        def teach(rs,w):return [rs[i]for i in(0,5,10,15)]if a.mechanical else schedule(rs,w)
                        before=panel(core,Flat,select(phase[first]),ids,nr,observe,GenerationCase,score_raw,'pre-first',g,ss,log,guard);dose=[];waves=1 if a.mechanical else a.waves
                        for w in range(1,waves+1):dose.append(train_wave(core,Flat,teach(phase[first],w),Pair,w,arm,g,ss,log,nr,guard))
                        post=panel(core,Flat,select(phase[first]),ids,nr,observe,GenerationCase,score_raw,'post-first',g,ss,log,guard)
                        known=[x for x in post.values()if x['expected']];strict=not a.mechanical and len(known)==32 and all(x['exact']is True for x in known)
                        before_second=panel(core,Flat,select(phase[second]),ids,nr,observe,GenerationCase,score_raw,'pre-second',g,ss,log,guard)
                        for w in range(1,waves+1):dose.append(train_wave(core,Flat,teach(phase[second],w+waves),Pair,w+waves,arm,g,ss,log,nr,guard))
                        retention=panel(core,Flat,select(phase[first]),ids,nr,observe,GenerationCase,score_raw,'retention-first',g,ss,log,guard);after=panel(core,Flat,select(phase[second]),ids,nr,observe,GenerationCase,score_raw,'post-second',g,ss,log,guard)
                        old_keys=[k for k,x in post.items()if x['exact']];old=dict(prior_exact=len(old_keys),retained=sum(retention[k]['exact']is True for k in old_keys),per_source=[dict(source=k,exact_after=retention[k]['exact'],eventful_after=bool(retention[k]['ranks']and retention[k]['ranks'][0]['eventful']),actual_after=retention[k]['actual']['decision_ids'])for k in old_keys])
                        log(dict(stage='arm_terminal',status='COMPLETE',mode=arm,strict_first_acquired=strict,diagnostic_continuation=not strict,second_started=True,pre_first=summary(before),post_first=summary(post),pre_second=summary(before_second),retention=summary(retention),post_second=summary(after),old_answers=old,dose=dose,rows=len(g.rows),sidecar=g.row_digest(),owner=nr.digest(core),clock=int(core.chemistry.tick),release_permitted=False));restore();log(dict(stage='arm_restored',mode=arm,owner=nr.digest(core),W=W,clock=0))
                emit(dict(stage='terminal',status='MECHANICAL_COMPLETE'if a.mechanical else'COMPLETE',owner=nr.digest(core),W=W,clock=0,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
            except BaseException as e:
                emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),release_permitted=False));raise
    finally:core.close()
if __name__=='__main__':main()
