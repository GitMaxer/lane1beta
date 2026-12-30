#!/usr/bin/env python3
"""V17d mechanism-only native A96, strict actual same-owner stock B dry-run.
No active phase, no dose actuator, fixed3719, no seed replacement.
"""
from __future__ import annotations
import argparse,contextlib,gzip,json,os,random,resource,sys,time,base64
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(BASE/'blue_hmce_performance/P18'))
from strict_path_audit import Anchor,FrozenReference,verify_chain
from run_safe_source_mechanism_v17b import *
from run_native_factorial_v17a import BareScope,receipt
from source_phase_witness_v17c import from_native_A,TickSlot,compare_tick_path
from temporal_dose_v18 import Actual
from run_safe_source_mechanism_v17b import pins as v17b_pins
FIXED=3719
def fixed_A(panel,w):
    require(w in (1,2,3),'fixed A96 waves');A=panel.groups['A_train'];k=tuple(A[(i+3*w+5*j)%16]for j in range(2)for i in range(16));require(len(k)==32 and all(k.count(s)==2 for s in A),'exact initial V17b ordered A96 roster');return k
class DrainedBare(BareScope):
    """Same original ordinary teacher; drain the passive raw cap every
    actual position rather than overflow its existing 512 event ceiling.
    No extra native call, unchanged 32-lesson wave boundary or training policy."""
    def __init__(self,events,emit,wave):
        super().__init__();self.events=events;self.emit=emit;self.wave=wave;self.n=0
    def drain(self):
        if self.events:
            e=list(self.events);self.events.clear();self.emit(dict(stage='v17d_A_passive_cap_chunk',wave=self.wave,chunk=self.n,events=e));self.n+=1
    def result(self,r):
        super().result(r);self.drain()
def train_A_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,keys,wave,emit,guard):
    ls=[rows[k]for k in keys];log=[]
    def rec(z):log.append(z);emit(z)
    with gate.scope([r['key']for r in ls]),NativeSourceScope(core,gate,[legacy[k]for k in dict.fromkeys(keys)],witnesses,'source_cue',rec,training=True,wave=wave,experimental_token=EXPERIMENT_TOKEN,instances=instances).scope()as source,rn.cap.observe_source(core,'stock')as events:
        s=DrainedBare(events,rec,wave);t=rn.ar.train(core,kit[2],ls,wave,s,rec,guard);s.drain()
    require(t['expected_positions']==64 and t['physical_ticks']==320 and len(s.rows)==64,'actual unchanged 32-lesson A wave ordinary teacher and physics')
    emit(dict(stage='v17d_A_wave_terminal',wave=wave,chunks=s.n,training=t,source_native_writes=sum(z['stage']=='v17_native_source_writer'for z in log),actual_phase_writer=False));return t
def exact_stock_rows(records,slotmap):
    ordered=tuple(slotmap.values());require(len(records)==len(ordered)and len(records)>0,'complete actual fixed ordinary stock slots')
    out=[];windows=[]
    for r,s in zip(records,ordered):
        ticks=tuple(r['ticks']);require(s.source_sha==r['source_instance_sha'] and s.lesson==r['lesson']and s.position==r['position']and s.phase==r['phase']and s.teacher_sha==sha(canon((tuple(r['prefix']),r['teacher_target'])))and ticks and ticks==tuple(range(ticks[0],ticks[-1]+1)),'literal source/actual prefix/phase/tick roster')
        require(r['v18_match'] is None and r['output_authority'] is False,'ordinary stock writer only, no actuator or target routing')
        if r['scored']:
            require(r['rounded_certificate']['before']==r['W_before']and r['rounded_certificate']['expected_after']==r['W_after']and r['ordinary_error']['raw_sha']==r['actual_writer_error']['raw_sha']and r['read']['raw_sha']==r['actual_writer_read']['raw_sha']and r['update_after']==r['update_before']+1,'actual native stock error/read/W rounded path and update')
        else:require(r['W_after']==r['W_before'] and r['actual_applied']==0. and r['update_after']==r['update_before'],'no eventless write')
        out.append(Actual(s,bool(r['scored']),float(r['actual_applied']),ticks[0]-1,ticks[-1],r['W_before'],r['W_after'],int(r['scored']),r['receipt_sha']));windows.append(ticks)
    return tuple(out),tuple(windows)
def anchor_of(st):return Anchor(st.raw_owner,st.W,st.tick)
def freeze_reference(records,slots,st,restored,train_sources):
    require(st==restored,'exact full current actual native owner components restored; no historical stamp equivalence')
    rr,windows=exact_stock_rows(records,slots);a=anchor_of(st)
    return FrozenReference(a,anchor_of(restored),tuple(slots.values()),rr,windows,tuple(train_sources))
def compare_repeated(ref,refsha,actual,slots,anchor,restored,old,virtual):
    require(anchor==restored and ref.digest==refsha and ref.anchor==anchor_of(anchor),'exact immutable ordinary reference and raw owner rollback')
    ar,aw=exact_stock_rows(actual,slots);verify_chain(ar,aw,ref.slots,ref.anchor)
    k=('source_instance_sha','source_cue_receipt','physical_teacher_receipt','ticks','read','scores','ordinary_error','actual_writer_read','actual_writer_error','W_before','W_after','actual_applied','scored','rounded_certificate','prefix','teacher_target','update_before','update_after')
    rr=[dict(lesson=x['lesson'],position=x['position'],identity=all(x.get(f)==y.get(f)for f in k),different=[f for f in k if x.get(f)!=y.get(f)])for x,y in zip(old,actual)]
    t=compare_tick_path(tuple(TickSlot.from_writer(r)for r in old),tuple(TickSlot.from_writer(r)for r in actual),reference_initial_tick=anchor.tick,comparison_initial_tick=anchor.tick);vv=[]
    require(len(virtual)==len(ref.slots),'complete virtual detached probes')
    for s,r,v,rr0 in zip(ref.slots,ar,virtual,ref.stock):
        target=ref.fraction*rr0.applied;require(v['source_instance_sha']==s.source_sha and v['lesson']==s.lesson and v['position']==s.position and not v['proposal_applied']and v['actual_stock_receipt_sha']==r.receipt_sha and v['virtual_target']==target,'virtual fixed per-slot cap, no actual write or carry')
        m=v['virtual_v18'];vv.append(dict(slot=s.index,target=target,virtual_qualified=m is not None and m['qualified'],virtual_underfill=v['virtual_underfill'],actual_stock=r.applied,proposal_applied=False))
    return dict(reference_sha=refsha,all_actual_stock_exact=all(r['identity']for r in rr),rows=rr,tick_path=t,virtual=vv,actual_W_path_matched_to_virtual_claim=False,actual_phase_writer=False,output_authority=False)
def unknown_pipeline(core,nr,panel,gate,legacy,witnesses,instances,asset_sha,emit):
    """Unlike V17b direct admission preflight: actual wrapped native prepare
    invoked under real cap and evaluation context; no foreign cleanup."""
    out=[]
    with nr.ExternalEvaluationBackupCache()as cache:
        for k in panel.unknown:
            s=legacy[k];before=owner_stamp(core,nr,panel,gate,asset_sha);logs=[];refused=False;events=[]
            with core.evaluation_context(external_backup_cache=cache):
                raw=core.compute_stimulus_vec64(list(witnesses[s.source_id].bpe.token_ids))
                try:
                    with gate.scope(),NativeSourceScope(core,gate,[s],witnesses,'source_cue',logs.append,training=False,wave=0,allow_known_rowless_read=True,experimental_token=EXPERIMENT_TOKEN,instances=instances).scope(),rn.cap.observe_source(core,'stock')as events:
                        core._prepare_language_query(s.prompt,raw)
                except (ValueError,RuntimeError)as e:require(str(e)=='exact known refs and literal source occurrence','specific unknown literal refusal in actual wrapped prep');refused=True
                require(refused and [r['stage']for r in events]==['raw_query'] and not logs,'actual prep observed and refused before real cleanup/physical, no foreign cue')
            after=owner_stamp(core,nr,panel,gate,asset_sha);require(before==after,'exact current unknown scoped preparation owner rollback')
            q=dict(stage='v17d_unknown_actual_wrapped_prepare',source_instance_sha=k,raw_sha=s.digest,events=events,scope_receipts=logs,owner_before=asdict(before),owner_after=asdict(after),actual_prepare_calls=1,actual_cleanup_calls=sum(r['stage']=='ca3_cleanup'for r in events),foreign_cue=False,ordinary_free_output_claim=False);out.append(q);emit(q)
    return out

def run(a,emit,prior):
    kit=rn.ar.source(a.repo,a.assets);torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=kit;donor=load_donor(a.donor);Observed=observed_scope_class(donor);torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(FIXED);np.random.seed(FIXED);torch.manual_seed(FIXED);start=time.monotonic()
    require(rn.ar.available()>=3145728,'bounded actual owner start')
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded actual A96 stock mechanism owner')
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=FIXED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    initial=None
    try:
        core.spiking_language_loop.ensure_tokens(list(range(VOCAB)));nr.check_vocab(core,list(range(VOCAB)));panel=build_panel(lambda raw:tokenize_actual(core,raw));require(panel.source_registry_sha==json.loads((HERE/'results_v17/source_registry.json').read_text())['source_registry_sha'],'exact frozen source roster')
        legacy,rows,instances=source_rows(panel);witnesses={s.source_id:expanded_witness(core,s)for s in legacy.values()};asset_sha=H({n:sha((a.assets/'data/gpt2'/n).read_bytes())for n in ('vocab.json','merges.txt')});gate=Gate(core,tuple(legacy.values()),'keyed',emit,capacity=128,key_fn=key,parse_fn=parse)
        def snapshot():return (core.export_runtime_state(),owner_stamp(core,nr,panel,gate,asset_sha),tuple(frozenset(r)for r in gate.rows),torch.get_rng_state().clone(),random.getstate(),np.random.get_state())
        def restore(s):
            core.load_runtime_state(s[0],remove_missing_attributes=True);torch.set_rng_state(s[3]);random.setstate(s[4]);np.random.set_state(s[5]);gate.rows=[set(r)for r in s[2]];z=owner_stamp(core,nr,panel,gate,asset_sha)
            if z!=s[1]:emit(dict(stage='v17d_raw_current_owner_restore_mismatch',expected=asdict(s[1]),actual=asdict(z),different=[k for k in asdict(z)if getattr(z,k)!=getattr(s[1],k)],raw_parity_waived=False))
            require(z==s[1],'exact current native raw owner/W/clock/RNG/CA3/Mesh/source lease restore, no historical cache normalization');return z
        def terminal(status,**kw):
            restore(initial);emit(dict(stage='terminal',status=status,seed=FIXED,exact_original_restore=True,active_phase=False,active_factorial=False,release_permitted=False,wall=time.monotonic()-start,**kw))
        initial=snapshot();A=panel.A;emit(dict(stage='v17d_start',seed=FIXED,registry=panel.source_registry_sha,owner=asdict(initial[1]),prior=prior,A_schedule=[list(fixed_A(panel,w))for w in (1,2,3)],active_phase=False))
        pre=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A-pristine',True,asset_sha)
        if all(z['exact']for z in pre.values()):terminal('A_NOT_QUALIFIED_ALREADY_EXACT',A_acquired=False,B_started=False);return
        for w in (1,2,3):train_A_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,fixed_A(panel,w),w,emit,guard)
        post=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A96',True,asset_sha);n=sum(z['exact']for z in post.values());emit(dict(stage='v17d_A_gate',exact=n,n=len(A),acquired=n==len(A),old_exact_sources=[k for k,z in post.items()if z['exact']],same_current_owner=True))
        if n!=len(A):terminal('A_NOT_QUALIFIED_NO_B',A_acquired=False,A_exact=n,B_started=False);return
        # Detached static old-margin guard diagnostic only, never modifies W.
        # Position-aware actual native raw read receipts, exact 16×2 inventory.
        try:
            Q,X,targets,floor,old_guard=make_guard(core,nr,panel,post,emit);now=owner_stamp(core,nr,panel,gate,asset_sha)
            gb,reads=from_native_A(panel,post,owner_sha=now.raw_owner,basis_sha=receipt(Q)['raw_sha'],margin_reserve_sha=receipt(floor)['raw_sha'],feature_hash=lambda a:nr.data_sha256(torch.from_numpy(a)));gsha=gb.verify(panel);require(np.array_equal(reads,X.numpy()),'exact position-aware raw guard X, no held fit or dropped STOP')
        except (ValueError,RuntimeError)as e:
            if str(e)not in ('actual static train-only old A read margin guard','actual native old A reserve valid'):raise
            terminal('A_ACQUIRED_STATIC_GUARD_NOT_QUALIFIED_NO_B',A_acquired=True,A_exact=n,B_started=False,guard_reason=str(e));return
        anchor=snapshot();require(anchor[1]==now,'same current acquired native owner frozen after passive guard');emit(dict(stage='v17d_A_position_guard',owner=asdict(anchor[1]),guard=asdict(gb),guard_sha=gsha,old_detached_guard_sha=old_guard,static_margin_not_native_score_claim=True,guard_activated=False))
        by={}
        for k in panel.Btrain:
            s=panel.sources[k];by.setdefault((s.pair,s.role),k)
        B=tuple(by[k]for k in sorted(by));require(len(B)==4,'four preregistered ordinary B TRAIN source pairs/roles');slots=slot_map(rows,B,10);lookup=lambda l,p:slots[(l,p)]
        # Actual known rowless and unknown preparation before B, same current A.
        rowless=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,(panel.groups['B_pair'][0],panel.groups['B_both'][0]),'source_cue',emit,guard,'A-anchor-known-rowless',True,asset_sha)
        for z in rowless.values():
            q=[x for x in z['source_receipts']if x['stage']=='v17_source_selected'];ap=[x for x in z['source_receipts']if x['stage']=='v17_actual_apical_context'];require(len(q)==1 and q[0]['rowless_known_geometry'] and q[0]['selected_row'] is None and not q[0]['foreign_fallback'] and not z['learned_row_authority'] and ap and all(x['row']is None for x in ap),'actual known composition native rowless no foreign cue')
        unknown_pipeline(core,nr,panel,gate,legacy,witnesses,instances,asset_sha,emit)
        # Within this exact acquired owner, verify raw portability BEFORE any B.
        try:restore(anchor)
        except ValueError as e:
            if str(e)!='exact current native raw owner/W/clock/RNG/CA3/Mesh/source lease restore, no historical cache normalization':raise
            terminal('A_ACQUIRED_PRE_B_RAW_OWNER_RESTORE_NO_GO',A_acquired=True,A_exact=n,B_started=False,raw_parity_waived=False);return
        try:
            fac=lambda cb:Observed(core.spiking_language_loop,Q,'stock',emit,cb,lookup)
            _,refwr,_=train_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,B,10,'source_cue',emit,guard,fac)
        finally:restored=restore(anchor)
        ref=freeze_reference(refwr,slots,anchor[1],restored,B);ref_sha=ref.digest;emit(dict(stage='v17d_P18_reference',reference=asdict(ref),reference_sha=ref_sha,actual_reference_stock=True,activation=False))
        references={(s.slot.lesson,s.slot.position):s for s in ref.ref()};dry=[]
        def fac2(cb):
            require(ref.digest==ref_sha,'immutable P18 reference prior to repeated ordinary teacher')
            v=DryObserved(Observed,core.spiking_language_loop,emit,cb,lookup,reference=references);dry.append(v);return v
        try:_,actual,_=train_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,B,10,'source_cue',emit,guard,fac2)
        finally:restored2=restore(anchor)
        result=compare_repeated(ref,ref_sha,actual,slots,anchor[1],restored2,refwr,dry[0].records);emit(dict(stage='v17d_stock_repeat',**result))
        terminal('SAFE_ACQUIRED_A_STOCK_DRYRUN_COMPLETE'if result['all_actual_stock_exact']and result['tick_path']['physical_time_equivalence']else'SAFE_ACQUIRED_A_REPEAT_NOT_EXACT',A_acquired=True,A_exact=n,B_started=True,reference_positions=len(refwr),repeat_positions=len(actual),actual_phase_writer_activated=False)
    finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--donor',type=Path,required=True);p.add_argument('--verify-only',action='store_true');p.add_argument('--run-mechanism-only',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--seconds',type=int,default=2400);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();a.donor=a.donor.resolve()
    v17b_pins();prior=prerequisite_receipts();pin=json.loads((HERE/'V17D_SOURCE_PINS.json').read_text())
    for k,v in pin.items():require(sha((HERE.parents[2]/k).read_bytes())==v,'exact frozen additive source '+k)
    load_donor(a.donor);rn.ar.source(a.repo,a.assets)
    if a.verify_only:
        require(not a.run_mechanism_only and a.out is None,'verification no native owner');from salience_fixture_v9 import Fixture
        f=Fixture(a.repo,a.assets/'data/gpt2',seed=FIXED);panel=build_panel(f.tokenize);require(panel.source_registry_sha==json.loads((HERE/'results_v17/source_registry.json').read_text())['source_registry_sha'],'exact source registry')
        print(json.dumps(dict(stage='V17D_ACQUIRED_SAFE_PREFLIGHT',seed=FIXED,sources=len(panel.sources),pins=len(pin),A96=len(sum((fixed_A(panel,w)for w in (1,2,3)),())),native_owner_created=False,active_phase=False,active_factorial=False),sort_keys=True));return
    require(a.run_mechanism_only and a.out is not None,'explicit assigned safe mechanism-only owner slot, fixed seed3719')
    with a.out.open('xb')as handle,gzip.GzipFile(filename='',mode='wb',fileobj=handle,mtime=0,compresslevel=3)as g:
        count=0
        def emit(z):
            nonlocal count
            b=(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();count+=len(b);require(count<=1024**3,'bounded raw receipts');g.write(b);g.flush()
        try:run(a,emit,prior)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),active_phase=False,active_factorial=False,release_permitted=False,disposable_owner_discarded=True));raise
if __name__=='__main__':main()
