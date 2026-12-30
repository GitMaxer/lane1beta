#!/usr/bin/env python3
"""Safe prospective actual mechanism-only diagnostic, NO active phase writer.
Explicit assigned slot required. Exact V17a remains frozen; no full factorial.
"""
from __future__ import annotations
import argparse,contextlib,gzip,json,os,random,resource,sys,time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;sys.path.insert(0,str(HERE.parents[2]))
from run_native_factorial_v17a import (rn,build_panel,tokenize_actual,source_rows,expanded_witness,owner_stamp,train_wave,panel_read,make_guard,load_donor,observed_scope_class,NativeSourceScope,EXPERIMENT_TOKEN,Gate,key,parse,H,VOCAB,EOS,require,sha,canon,h)
from run_native_factorial_v17a import pins as v17a_pins
from acquisition_v12 import exact_sgd_expected
from temporal_dose_v18 import Slot,Reference,match_slot
from ziwago.cortex.spiking_language import _PREDICTIONS,_credit_stamp
PRIOR={
 'blue_hmce_engineering/results_v11_actual/final.json':'115a47bacb1e1ff9855be930fae6a4447859bbb9ac1638e865a4b1baf989501f',
 'blue_hmce_performance/P16/result.json':'dcabad849b8550f894c3ab11caa8e20a3d041972b542d4c24a7a091539203f40',
 'blue_hmce_performance/P17/result.json':'10ca0135111cea66ec3d555b99f586c8961e3d6cc42f4e6d7dfb9846dd93f8ff',
 'blue_hmce_engineering/V17A_SHA256SUMS':'9504b0d1a7c4adf56f55c25eff826cb6bdb8e1bf284e4e903fdda1d85af9dc5d',
}

def prerequisite_receipts():
    p={k:json.loads((BASE/k).read_text())for k in PRIOR if k.endswith('.json')};require(all(sha((BASE/k).read_bytes())==v for k,v in PRIOR.items()),'exact independently verified previous actual/fixture evidence pins')
    a=p['blue_hmce_engineering/results_v11_actual/final.json'];b=p['blue_hmce_performance/P16/result.json'];c=p['blue_hmce_performance/P17/result.json'];t=a['terminal']
    require(a['completed']and t['status']=='COMPLETE'and t['stock_exact_parity']==24 and t['direct_g8_exact_parity']==8 and t['train_ticks']==0 and t['release_permitted'] is False,'actual V11 read-only input gate, no writer promotion')
    require(b['terminal']['status']=='SCOPED_SAME_OWNER_PHASE_WITNESS_COMPLETE'and b['terminal']['actual_owner_restored']and not b['terminal']['raw_strict_parity_waived']and not b['terminal']['active_credit']and b['terminal']['independent_eventful_joins']==4,'independent actual stock V12e phase witness, raw prior FAIL preserved')
    require(len(c['V12e']['stock_positions'])==16 and c['V12e']['stock_actual_error_bytes_verified']==16 and not c['native_activation']and not c['factorial_computed'],'independent ordinary native teacher error proof only')
    return dict(pins=PRIOR,scope='safe actual source/ordinary stock writer mechanism only; phase3679 not independently functionally replicated',active_phase=False,active_factorial=False,production=False)

def pins():
    p=json.loads((HERE/'V17B_SOURCE_PINS.json').read_text());root=HERE.parents[2]
    for k,v in p.items():require(sha((root/k).read_bytes())==v,'exact frozen safe mechanism source '+k)
    v17a_pins();return p

def slot_map(rows,keys,wave,start=0):
    d={};i=start
    for n,k in enumerate(keys):
        r=rows[k];lesson=f'wave{wave}-{n}-{r["key"]}';ids=tuple(r['response_ids'])+(EOS,)
        for p,t in enumerate(ids):
            ph='STOP'if t==EOS else'ONSET'if p==0 else'CONTINUE';d[(lesson,p)]=Slot(i,k,lesson,p,ph,sha(canon((ids[:p],t))));i+=1
    return d

class DryObserved:
    """Ordinary original donor-stock observer only. V18 evaluated read-only
    immediately before native teacher, candidate proposal NEVER applied.
    """
    def __init__(self,Observed,loop,emit,source_receipt,slot_lookup,*,reference=None):
        q=torch.eye(loop.d_features,dtype=torch.float64)[:,:1].clone();self.inner=Observed(loop,q,'stock',emit,source_receipt,slot_lookup);self.loop=loop;self.emit=emit;self.lookup=slot_lookup;self.reference=reference;self.dry=None;self.records=[];self.mode='stock_observe_V18_proposal_not_applied'
    @property
    def patched_sha(self):return self.inner.patched_sha
    @property
    def rows(self):return self.inner.rows
    @property
    def actual_records(self):return self.inner.actual_records
    def __enter__(self):self.inner.__enter__();return self
    def __exit__(self,*args):return self.inner.__exit__(*args)
    @contextlib.contextmanager
    def teacher(self,out,target,position,lesson,mod):
        l=self.loop;p=_PREDICTIONS.get(l);require(self.dry is None and p is not None and p[0]is out and p[3]==_credit_stamp(l,out,p[2]),'actual same-owner stock native prediction, no extra forward')
        slot=self.lookup(lesson,position);eventful=bool(l.last_spike_nonzero);before=h(l.w_projector);read=l.decoder_input(l.last_features).detach();err=-torch.softmax(p[2],dim=0);err[l.token_to_col[target]]+=1.;gain=l.learning_rate*min(2.5,max(0.,float(mod)))
        stock=exact_sgd_expected(l.w_projector,read,err,gain)if eventful else None
        if self.reference is None:
            # Pilot uses exact current ordinary stock prediction only; NOT an
            # independent calibrated pathway, prospectively separate mechanism.
            cap=0. if stock is None else .65*stock['rounded_norm'];kind='current_stock_prediction_mechanical_probe_not_independent_calibration'
        else:
            ref=self.reference[(lesson,position)];require(ref.slot==slot,'exact next actual separate independent reference slot');cap=.65*ref.stock_actual;kind='same_A_separate_ordinary_reference_no_candidate'
        virtual=match_slot(l.w_projector,read,err,gain,cap)if eventful else None;require(h(l.w_projector)==before,'V18 dry-run exact native W unchanged')
        self.dry=dict(stage='v17b_detached_prewrite',lesson=lesson,source_instance_sha=slot.source_sha,position=position,phase=slot.phase,eventful=eventful,W_before=before,stock_prediction=stock,virtual_v18=virtual,virtual_target=cap,virtual_underfill=cap if virtual is None else virtual['underfill'],proposal_applied=False,kind=kind,independent_pathway_claim=False)
        try:
            with self.inner.teacher(out,target,position,lesson,mod):yield self
        finally:self.dry=None
    def result(self,r):
        d=self.dry;require(d is not None,'actual stock proposal preflight');self.inner.result(r);z=self.inner.actual_records[-1];require(z['W_before']==d['W_before']and z['scored']==d['eventful'],'actual stock result and dry-run owner slot')
        if z['scored']:
            require(z['rounded_certificate']==d['stock_prediction']and z['W_after']==d['stock_prediction']['expected_after']and z['read']['raw_sha']==z['actual_writer_read']['raw_sha']and z['ordinary_error']['raw_sha']==z['actual_writer_error']['raw_sha']and z['v18_match']is None,'actual native stock identity writer, V18 proposal not applied')
        else:require(z['actual_applied']==0. and z['W_before']==z['W_after'],'no eventless write, no cap fill')
        q=dict(d,actual_stock_receipt_sha=z['receipt_sha'],actual_stock_applied=z['actual_applied'],actual_stock_W_after=z['W_after'],actual_stock_error_unchanged=True,active_phase=False);q['receipt_sha']=sha(canon(q));self.records.append(q);self.emit(q)

def unknown_refusal(core,nr,panel,gate,legacy,witnesses,instances,asset_sha,emit):
    out=[]
    for k in panel.unknown:
        s=legacy[k];before=owner_stamp(core,nr,panel,gate,asset_sha);no=False
        try:
            with gate.scope(),NativeSourceScope(core,gate,[s],witnesses,'source_cue',emit,training=False,wave=0,allow_known_rowless_read=True,experimental_token=EXPERIMENT_TOKEN,instances=instances).scope()as sc:sc._source(s.prompt)
        except (ValueError,RuntimeError)as e:require(str(e)=='exact known refs and literal source occurrence','specific unknown source refusal, not generic native failure');no=True
        after=owner_stamp(core,nr,panel,gate,asset_sha);require(no and before==after,'unknown scoped request exact owner/lease/no foreign cleanup');x=dict(source_instance_sha=k,raw_sha=s.digest,reason='unknown_reference_before_any_native_experiment',before=before.__dict__,after=after.__dict__,actual_native_scoped_cleanup_calls=0,foreign_cue=False,source_authority=False,output_authority=False);out.append(x);emit(dict(stage='v17b_unknown_refusal',**x))
    return out

def run(a,emit,prior):
    kit=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=kit;donor=load_donor(a.donor);Observed=observed_scope_class(donor);torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);start=time.monotonic()
    require(rn.ar.available()>=3145728,'bounded safe actual owner start')
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded safe mechanism owner')
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(VOCAB)));nr.check_vocab(core,list(range(VOCAB)));pre_BPE=nr.digest(core);panel=build_panel(lambda raw:tokenize_actual(core,raw));require(panel.source_registry_sha==json.loads((HERE/'results_v17/source_registry.json').read_text())['source_registry_sha'],'exact frozen actual source roster');legacy,rows,instances=source_rows(panel);witnesses={s.source_id:expanded_witness(core,s)for s in legacy.values()};asset_sha=H({n:sha((a.assets/'data/gpt2'/n).read_bytes())for n in ('vocab.json','merges.txt')});gate=Gate(core,tuple(legacy.values()),'keyed',emit,capacity=128,key_fn=key,parse_fn=parse)
        def snapshot():return (core.export_runtime_state(),owner_stamp(core,nr,panel,gate,asset_sha),tuple(frozenset(r)for r in gate.rows),torch.get_rng_state().clone(),random.getstate(),np.random.get_state())
        def restore(s):
            core.load_runtime_state(s[0],remove_missing_attributes=True);torch.set_rng_state(s[3]);random.setstate(s[4]);np.random.set_state(s[5]);gate.rows=[set(r)for r in s[2]];require(owner_stamp(core,nr,panel,gate,asset_sha)==s[1],'exact original raw owner/W/clock/RNG/CA3/Mesh/source lease restore')
        initial=snapshot();emit(dict(stage='v17b_start',seed=a.seed,mode=a.mode,prior=prior,before_BPE=pre_BPE,owner=initial[1].__dict__,registry=panel.source_registry_sha,source_only_mechanism=True,active_phase=False,active_factorial=False,raw_strict_parity_waived=False))
        # Two ordinary train literals, independent known pair groups. Native
        # source-only geometry under test, stock phase writer only, discarded.
        first=panel.groups['A_train'][0];second=next(k for k in panel.groups['A_train']if panel.sources[k].pair!=panel.sources[first].pair);pilot=(first,second);slots=slot_map(rows,pilot,100);lookup=lambda l,p:slots[(l,p)]
        def factory(cb):return DryObserved(Observed,core.spiking_language_loop,emit,cb,lookup)
        try:
            tr,wr,lg=train_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,pilot,100,'source_cue',emit,guard,factory);require(len(wr)==4,'four actual ordinary stock teacher positions');known=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,pilot,'source_cue',emit,guard,'safe-known-native-rows',True,asset_sha)
            rowless=(panel.groups['B_pair'][0],panel.groups['B_both'][0]);rowless_read=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,rowless,'source_cue',emit,guard,'safe-known-composition-rowless',True,asset_sha)
            require(all(not z['learned_row_authority']for z in rowless_read.values()),'known novel composition physical cue, no learned row authority')
            unk=unknown_refusal(core,nr,panel,gate,legacy,witnesses,instances,asset_sha,emit)
            emit(dict(stage='v17b_pilot_terminal',ordinary_stock_positions=len(wr),actual_source_writer_rows=len([z for z in lg if z['stage']=='v17_native_source_writer']),actual_source_rows=len(gate.rows),known_eligible_read_count=sum(z['learned_row_authority']for z in known.values()),rowless_no_learned_row=len(rowless_read),unknown_zero_scope=len(unk),A_not_claimed_acquired=True,active_phase=False,release_permitted=False))
        finally:restore(initial)
        if a.mode=='pristine-pilot':emit(dict(stage='terminal',status='SAFE_MECHANISM_PILOT_COMPLETE',exact_original_restore=True,A_acquired=False,active_phase=False,active_factorial=False,release_permitted=False,wall=time.monotonic()-start));return
        # One predeclared A96 attempt; failed A means no B. No seed substitution,
        # no adaptive extra lessons. Pilot has already given useful mechanism evidence.
        A=panel.A;Atrain=panel.groups['A_train'];pre=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A-pristine',True,asset_sha)
        if all(z['exact']for z in pre.values()):restore(initial);emit(dict(stage='terminal',status='A_NOT_QUALIFIED_ALREADY_EXACT',B_started=False,active_phase=False,release_permitted=False));return
        for w in (1,2,3):
            keys=tuple(Atrain[(i+3*w+5*j)%16]for j in range(2)for i in range(16));train_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,keys,w,'source_cue',emit,guard)
        post=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A96',True,asset_sha);n=sum(z['exact']for z in post.values());emit(dict(stage='v17b_A_gate',exact=n,n=len(A),acquired=n==len(A),same_owner=True,phase_writer=False))
        if n!=len(A):restore(initial);emit(dict(stage='terminal',status='A_NOT_QUALIFIED_SAFE_PILOT_ONLY',A_exact=n,B_started=False,exact_original_restore=True,active_phase=False,release_permitted=False));return
        # Same genuine acquired A owner. No phase/slack update; old A guard is
        # observational provenance only, not an intervention.
        try:Q,X,targets,floor,guard_sha=make_guard(core,nr,panel,post,emit)
        except (ValueError,RuntimeError) as e:
            # Failed static guard is NOT a failed free A acquisition. No B
            # branch is run in this conservative protocol; do not fabricate Q.
            if str(e) not in ('actual static train-only old A read margin guard','actual native old A reserve valid'):raise
            restore(initial);emit(dict(stage='terminal',status='SAFE_A_ACQUIRED_STATIC_GUARD_NOT_QUALIFIED',A_exact=n,B_started=False,guard_reason=str(e),exact_original_restore=True,active_phase=False,active_factorial=False,release_permitted=False));return
        anchor=snapshot();emit(dict(stage='v17b_acquired_A_anchor',owner=anchor[1].__dict__,guard_sha=guard_sha,old_A_source_instances=list(A),active_phase=False))
        # Four prespecified B known inputs: one per pair × role, no held fit.
        by={}
        for k in panel.Btrain:
            s=panel.sources[k];by.setdefault((s.pair,s.role),k)
        B=tuple(by[k]for k in sorted(by));require(len(B)==4,'independent source/role ordinary calibration inventory');slots=slot_map(rows,B,10);lookup=lambda l,p:slots[(l,p)]
        # Actual source scope identical to repeated diagnostic branch; ordinary
        # stock SLL writer, no phase writer; capture independent reference path.
        try:
            fac=lambda cb:Observed(core.spiking_language_loop,Q,'stock',emit,cb,lookup)
            _,refwr,reflog=train_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,B,10,'source_cue',emit,guard,fac);require(len(refwr)==8,'complete ordinary stock reference positions')
            reference={(z['lesson'],z['position']):Reference(slots[(z['lesson'],z['position'])],float(z['actual_applied']),bool(z['scored']),z['receipt_sha'])for z in refwr};emit(dict(stage='v17b_fixed_actual_reference',slots=[dict(index=r.slot.index,source_instance_sha=r.slot.source_sha,lesson=r.slot.lesson,position=r.slot.position,phase=r.slot.phase,actual=r.stock_actual,eventful=r.eventful,receipt_sha=r.audit_sha)for r in reference.values()],phase_writer=False))
        finally:restore(anchor)
        dry=[]
        def fac2(cb):
            z=DryObserved(Observed,core.spiking_language_loop,emit,cb,lookup,reference=reference);dry.append(z);return z
        try:
            _,repwr,replog=train_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,B,10,'source_cue',emit,guard,fac2)
            require(len(repwr)==len(refwr)==len(dry[0].records)==8,'complete repeated ordinary stock/dry-run positions')
            keys=('source_instance_sha','source_cue_receipt','physical_teacher_receipt','ticks','read','scores','ordinary_error','actual_writer_read','actual_writer_error','W_before','W_after','actual_applied','scored','rounded_certificate')
            same=[dict(lesson=x['lesson'],position=x['position'],identity=all(x.get(k)==y.get(k)for k in keys),different=[k for k in keys if x.get(k)!=y.get(k)])for x,y in zip(refwr,repwr)];virtual=[dict(lesson=z['lesson'],position=z['position'],phase=z['phase'],virtual_target=z['virtual_target'],virtual_underfill=z['virtual_underfill'],virtual_qualified=z['virtual_v18'] is not None and z['virtual_v18']['qualified'],actual_stock_applied=z['actual_stock_applied'],proposal_applied=False)for z in dry[0].records]
            emit(dict(stage='v17b_actual_same_A_stock_repeat',all_exact=all(z['identity']for z in same),per_slot=same,dry_run=virtual,actual_phase_writer_activated=False,virtual_path_not_applied=True,underfill_no_repair=True))
        finally:restore(anchor)
        # Known compositional rowless source and unknown refusal on exact A owner.
        rowless=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,(panel.groups['B_pair'][0],panel.groups['B_both'][0]),'source_cue',emit,guard,'A-anchor-known-rowless',True,asset_sha);require(all(not z['learned_row_authority']for z in rowless.values()),'known rowless composition no learned row');unknown_refusal(core,nr,panel,gate,legacy,witnesses,instances,asset_sha,emit);restore(anchor);restore(initial)
        emit(dict(stage='terminal',status='SAFE_ACQUIRED_A_STOCK_DRYRUN_COMPLETE'if all(z['identity']for z in same)else'SAFE_ACQUIRED_A_STOCK_REPEAT_NOT_EXACT',A_acquired=True,actual_A_exact=n,reference_positions=8,dry_run_positions=8,exact_original_restore=True,actual_phase_writer_activated=False,active_factorial=False,release_permitted=False,wall=time.monotonic()-start))
    finally:core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--donor',required=True,type=Path);p.add_argument('--seed',required=True,type=int);p.add_argument('--mode',choices=('pristine-pilot','acquired-A-dryrun'),default='pristine-pilot');p.add_argument('--verify-only',action='store_true');p.add_argument('--run-mechanism-only',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--seconds',type=int,default=2400);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();pin=pins();prior=prerequisite_receipts();donor=load_donor(a.donor);observed_scope_class(donor);rn.ar.source(a.repo,a.assets)
    if a.verify_only:
        require(not a.run_mechanism_only and a.out is None,'verify-only no owner/output');from salience_fixture_v9 import Fixture
        f=Fixture(a.repo,a.assets/'data/gpt2',seed=a.seed);panel=build_panel(f.tokenize);require(panel.source_registry_sha==json.loads((HERE/'results_v17/source_registry.json').read_text())['source_registry_sha'],'exact frozen source registry');print(json.dumps(dict(stage='V17B_SAFE_PREFLIGHT_PASS',sources=len(panel.sources),pins=len(pin),prior=prior,native_owner_created=False,active_phase=False,active_factorial=False),sort_keys=True));return
    require(a.run_mechanism_only and a.out is not None,'explicit assigned safe mechanism-only owner slot, no default run')
    with a.out.open('xb')as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=3)as g:
        written=0
        def emit(z):
            nonlocal written
            b=(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();written+=len(b);require(written<=1024**3,'bounded safe native raw evidence');g.write(b);g.flush()
        try:run(a,emit,prior)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),active_phase=False,active_factorial=False,release_permitted=False,discarded_disposable_owner=True));raise
if __name__=='__main__':main()
