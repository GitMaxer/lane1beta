#!/usr/bin/env python3
"""Actual prospective V17 source × phase harness, native execution hard-closed.
Source/asset/runtime/donor preflight only by default; no owner in verification.
Future independently pinned qualification adapter required before run body.
"""
from __future__ import annotations
import argparse,contextlib,functools,gzip,hashlib,json,random,resource,sys,time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;sys.path.insert(0,str(HERE.parents[2]))
for p in (BASE/'next_native',BASE/'blue_hmce_native',BASE/'blue_hmce_relation_gate',BASE/'blue_hmce_address_provenance',BASE/'blue_hmce_pole_provenance',HERE):sys.path.insert(0,str(p))
import run_native as rn
from source_phase_factorial_v17 import build_panel,Plan,ARMS,OwnerStamp,H,VOCAB,PREREQUISITES
from native_source_scope_v17a import NativeSourceScope,expanded_witness,EXPERIMENT_TOKEN
from native_phase_adapter_v17a import load_donor,observed_scope_class,BudgetBridge,receipt
from temporal_dose_v18 import Slot,Reference
from source_panel import Source
from g12_source_panel import parse,key
from relation_gate import Gate,digest as bank_digest,hook
from run_acquisition_v12b import BareScope
from acquisition_v12 import h
from typed_geometry import require,sha,canon
EOS=50256
# No observed result can authorize itself. This immutable revision has no
# approved activation manifest; future independent reviewed exact artifact pins
# must be added by a separate prospective revision after prerequisites are met.
APPROVED_QUALIFICATION_PINS={}
NATIVE_GATE_TOKEN=object()

def pins():
    p=json.loads((HERE/'V17A_SOURCE_PINS.json').read_text());root=HERE.parents[2]
    for k,v in p.items():require(sha((root/k).read_bytes())==v,'exact frozen native/component source '+k)
    return p

def verify_activation():
    require(set(APPROVED_QUALIFICATION_PINS)==set(PREREQUISITES),'native execution CLOSED: independently qualified actual gates not pinned (3681 functional replication not qualified; hidden source/writer qualification also pending)')
    raise RuntimeError('V17a prospective frozen harness: separate authorized native gate adapter required')

def tokenize_actual(core,raw):
    from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
    ids=tuple(core.encode_text(raw.decode()));pieces=tuple(bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids);require(b''.join(pieces)==b' '+raw,'actual full native GPT2 source bytes');return ids,pieces

def source_rows(panel):
    legacy={};rows={};instances={}
    for k,s in panel.sources.items():
        leg=Source(s.source_id,s.revision,s.raw,s.split,'A'if s.facet=='color'else'B',s.grammar);legacy[k]=leg;instances[s.source_id]=k
        t=panel.targets.get(k);rows[k]=dict(key=leg.source_id,source_instance_sha=k,prompt=s.raw.decode(),prompt_ids=s.ids,response_ids=()if t is None else t.tokens[:-1],response=None if t is None else t.text,split=s.split,category=s.category,raw_sha=sha(s.raw))
    return legacy,rows,instances

def actual_slot_map(panel,rows,wave0):
    """Fixed source-only lesson instance and separate ordinary teacher chronology."""
    out={};i=0
    for l in panel.lessons:
        row=rows[l.source_sha];wave=wave0+l.wave;lesson=f'wave{wave}-{l.ordinal}-{row["key"]}'
        for p,t in enumerate(l.teacher_ids):
            ph='STOP'if t==EOS else'ONSET'if p==0 else'CONTINUE';out[(lesson,p)]=Slot(i,l.source_sha,lesson,p,ph,sha(canon((l.teacher_ids[:p],t))));i+=1
    require(len(out)==192,'frozen actual B slots');return out

class StockCalibrationObserver:
    """Passive source observer only. Ordinary stock B calibration; discarded.
    No source transport/row gate, no extra encode or forward. All exact IDs from
    native preflight, actual native source/physical teacher receipt only.
    """
    def __init__(self,core,rows,wave,emit):self.core=core;self.rows=tuple(rows);self.wave=wave;self.emit=emit;self.i=-1;self.current=None;self.last=None
    def source_receipt(self,lesson,position,out):
        r=self.last;require(r is not None and r['lesson']==lesson and r['position']==position and r['out']is out,'actual stock calibration teacher source/prefix/out join');return {k:v for k,v in r.items()if k!='out'}
    @contextlib.contextmanager
    def scope(self):
        c=self.core;pr=c._prepare_language_query;tk=c._language_token_components
        @functools.wraps(pr)
        def prepare(prompt,q,*a,**kw):
            self.i+=1;require(self.i<len(self.rows)and prompt==self.rows[self.i]['prompt'],'exact actual stock calibration source order');s=self.rows[self.i];out=pr(prompt,q,*a,**kw);lesson=f'wave{self.wave}-{self.i}-{s["key"]}'
            r=dict(lesson=lesson,source_sha=s['raw_sha'],source_instance_sha=s['source_instance_sha'],actual_native_input=receipt(q),actual_native_prepared=receipt(out[0]),mode='ordinary_stock_calibration',source_ids=s['prompt_ids']);r['cue_sha']=sha(canon(r));self.current=r;self.emit(dict(stage='v17_stock_source',**r));return out
        @functools.wraps(tk)
        def token(q,prefix,pos,*a,**kw):
            require(self.current is not None,'actual stock prepared source before teacher');r=tk(q,prefix,pos,*a,**kw);out=r[1];frames=tuple(out.zone_event_frames);ticks=tuple(f.tick_id for f in frames)
            fs=[dict(tick=f.tick_id,active=list(f.active_zone_ids),mesh=receipt(f.mesh_activity),spikes=receipt(f.spikes_by_zone),router=receipt(f.router_input)if isinstance(getattr(f,'router_input',None),torch.Tensor)else None)for f in frames]
            self.last=dict(lesson=self.current['lesson'],source_sha=self.current['source_sha'],source_instance_sha=self.current['source_instance_sha'],cue_sha=self.current['cue_sha'],physical_sha=sha(canon(fs)),prefix=list(prefix),position=int(pos),ticks=ticks,eventful=bool(c.spiking_language_loop.last_spike_nonzero),out=out);self.emit(dict(stage='v17_stock_token_physical',**{k:v for k,v in self.last.items()if k!='out'},frames=fs));return r
        with hook(c,'_prepare_language_query',prepare),hook(c,'_language_token_components',token):yield self
        require(self.i==len(self.rows)-1,'complete actual stock calibration sources')

def selected_reader(core,nr,r):
    """Actual committed native first/termination read, never refit held data."""
    out=[]
    for x in r['ranks']:
        require(x['eventful'],'A old guard only actual eventful train reads')
        hits=[]
        for e in r['events']:
            if e['stage']=='decoder_component'and e['pos']==x['position']and e['prefix']==x['prefix']:
                b=__import__('base64').b64decode(e['read']['b64'],validate=True);a=np.frombuffer(b,dtype='<f4').copy()
                if nr.data_sha256(torch.from_numpy(a))==x['feature_sha256']:hits.append((a,e))
        require(hits,'exact actual committed native read/cap receipt');a,e=hits[-1];out.append((a,H(dict(rank=x,event=e,source=r['source_instance_sha']))))
    return out

def make_guard(core,nr,panel,A,emit):
    X=[];ts=[];sources=[];rr=[]
    for k in panel.groups['A_train']:
        p=A[k];require(p['exact']and p['source_instance_sha']==k,'old A TRAIN exact actual free response prerequisite')
        for i,(a,h0)in enumerate(selected_reader(core,nr,p)):
            X.append(a);ts.append(panel.targets[k].tokens[i]);sources.append(k);rr.append(h0)
    require(len(X)==32 and len(set(sources))==16,'actual A train-only content and natural STOP reads')
    a=np.stack(X).astype(np.float32);_,sv,V=np.linalg.svd(a.astype(np.float64),full_matrices=False);rank=int((sv>sv[0]*1e-6).sum());Q=torch.from_numpy(V[:rank,:].T.copy());x=torch.from_numpy(a);t=torch.tensor(ts,dtype=torch.long);scores=(x@core.spiking_language_loop.w_projector).double();idx=torch.arange(len(t));require(torch.equal(scores.argmax(1),t),'actual static train-only old A read margin guard')
    floor=.5*(scores[idx,t,None]-scores);require(bool((floor>=0.).all()),'actual native old A reserve valid')
    z=dict(source_instances=sources,actual_train_read_receipts=rr,X=receipt(x),basis=receipt(Q),margin_reserve=receipt(floor),target_columns_train_only=ts,rank=rank,heldout_fit=False,pristine_W=h(core.spiking_language_loop.w_projector));z['guard_sha']=sha(canon(z));emit(dict(stage='v17_actual_old_A_guard',**z));return Q,x,t,floor,z['guard_sha']

def owner_stamp(core,nr,panel,gate,asset_sha):
    s=core.export_runtime_state(reuse_tensors=True,versions={});root=s['core'];require('dendritic_plateau_readout'in root and 'chemistry'in root,'exact explicit native owner component export schema')
    owner=nr.data_sha256(s);require(owner==nr.digest(core),'actual raw whole owner stamp');require(core.spiking_language_loop.token_ids==list(range(VOCAB)),'canonical native full vocabulary order')
    rng=nr.data_sha256(dict(global_rng=s['rng'],organism_rng=s['organism_python_rng']));chem=nr.data_sha256(root['chemistry']);readout=nr.data_sha256(root['dendritic_plateau_readout']);mesh=nr.data_sha256(s['moe_cortex']);lease=H(dict(rows=gate.row_digest(),actual_bank=bank_digest(gate.ro),source_train_roster=panel.enrollment_sha,active=gate.active is not None))
    return OwnerStamp(owner,h(core.spiking_language_loop.w_projector),int(core.chemistry.tick),int(core.spiking_language_loop.total_updates),rng,chem,readout,mesh,lease,panel.enrollment_sha,rn.ar.RUNTIME,asset_sha,H(tuple(range(VOCAB))))

def panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,keys,mode,emit,guard,tag,allow_known_rowless,asset_sha):
    torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=kit;out={};st=owner_stamp(core,nr,panel,gate,asset_sha)
    with nr.ExternalEvaluationBackupCache()as cache:
        for k in keys:
            guard();s=legacy[k];row=rows[k];log=[];before=int(core.chemistry.tick)
            ref=GenerationCase(row['key'],row['key'],row['prompt'],(row['response']or'diagnostic-only',))
            with core.evaluation_context(external_backup_cache=cache):
                with gate.scope(),NativeSourceScope(core,gate,[s],witnesses,mode,log.append,training=False,wave=0,allow_known_rowless_read=allow_known_rowless,experimental_token=EXPERIMENT_TOKEN,instances=instances).scope(),rn.cap.observe_source(core,'stock')as events,observe(core,[],list(range(VOCAB)),1)as(ranks,recs):
                    gen=core.pure_neural_generate_response(row['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
                    end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,recs,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=VOCAB);actual.update(check)
            require(owner_stamp(core,nr,panel,gate,asset_sha)==st,'exact actual raw stock evaluation owner/source lease rollback')
            target=panel.targets[k].tokens;exact=actual['decision_ids']==list(target)and actual['learned_eos']and actual['eventless_decisions']==0 and actual['observed_output'].strip()==row['response'];p=dict(stage='v17_actual_free',tag=tag,source_instance_sha=k,raw_sha=row['raw_sha'],source_id=row['key'],category=row['category'],expected=list(target),actual=actual,ranks=ranks,receipts=recs,events=events,source_receipts=log,exact=exact,owner=st.__dict__,literal_source_scope_authority=True,learned_row_authority=any(z['stage']=='v17_source_selected'and z['selected_row'] is not None for z in log),target_output_authority=False,teacher_forced=False)
            emit(p);out[k]=p
    return out

def train_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,keys,wave,mode,emit,guard,scope_factory=None,calibration=False):
    torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=kit;ls=[rows[k]for k in keys];log=[]
    def rec(z):log.append(z);emit(z)
    if calibration:
        source=StockCalibrationObserver(core,ls,wave,rec)
        with source.scope(),rn.cap.observe_source(core,'stock')as events:
            phase_scope=scope_factory(source.source_receipt);t=rn.ar.train(core,Pair,ls,wave,phase_scope,rec,guard)
    else:
        with gate.scope([r['key']for r in ls]),NativeSourceScope(core,gate,[legacy[k]for k in dict.fromkeys(keys)],witnesses,mode,rec,training=True,wave=wave,experimental_token=EXPERIMENT_TOKEN,instances=instances).scope()as source,rn.cap.observe_source(core,'stock')as events:
            phase_scope=BareScope()if scope_factory is None else scope_factory(source.current_teacher);t=rn.ar.train(core,Pair,ls,wave,phase_scope,rec,guard)
    emit(dict(stage='v17_native_full_wave_cap',wave=wave,calibration=calibration,training=t,events=events));return t,getattr(phase_scope,'actual_records',()),log

def run_native(a,emit,approved):
    require(approved is NATIVE_GATE_TOKEN,'actual owner launch requires separate verified gate')
    # This body is an actual prospective harness; current CLI cannot reach it.
    torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=kit=rn.ar.source(a.repo.resolve(),a.assets.resolve());donor=load_donor(a.donor);Observed=observed_scope_class(donor);torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);start=time.monotonic()
    require(rn.ar.available()>=3400000,'bounded actual owner start')
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded prospective factorial owner')
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(VOCAB)));nr.check_vocab(core,list(range(VOCAB)));before_BPE=nr.digest(core);panel=build_panel(lambda raw:tokenize_actual(core,raw));require(panel.source_registry_sha==json.loads((HERE/'results_v17/source_registry.json').read_text())['source_registry_sha'],'actual source registry reproduced exact frozen plan');plan=Plan(panel,a.seed);legacy,rows,instances=source_rows(panel)
        witnesses={s.source_id:expanded_witness(core,s)for s in legacy.values()};asset_sha=H({n:sha((a.assets/'data/gpt2'/n).read_bytes())for n in ('vocab.json','merges.txt')});gate=Gate(core,tuple(legacy.values()),'keyed',emit,capacity=128,key_fn=key,parse_fn=parse)
        emit(dict(stage='v17_native_start',seed=a.seed,plan_sha=plan.digest,source_registry_sha=panel.source_registry_sha,source_enrollment_sha=panel.enrollment_sha,teacher_schedule_sha=panel.teacher_schedule_sha,before_BPE=before_BPE,actual_owner=owner_stamp(core,nr,panel,gate,asset_sha).__dict__,donor_update_source_sha=Observed.original_update_sha,phase_update_source_sha=Observed.edited_update_sha,active_default=False))
        A=panel.A;Atrain=panel.groups['A_train'];pre=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A-pristine',True,asset_sha)
        if all(r['exact']for r in pre.values()):emit(dict(stage='terminal',status='A_NOT_QUALIFIED_ALREADY_EXACT',B_started=False,release_permitted=False));return
        aq=None;post=None
        for w in range(1,10):
            schedule=tuple(Atrain[(i+3*w+5*j)%16]for j in range(2)for i in range(16));train_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,schedule,w,'source_cue',emit,guard)
            if w in (3,6,9):
                post=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,f'A{32*w}',True,asset_sha);exact=sum(r['exact']for r in post.values());emit(dict(stage='v17_A_checkpoint',wave=w,lessons=32*w,exact=exact,n=len(A)))
                if exact==len(A):aq=w;break
        if aq is None:emit(dict(stage='terminal',status='A_NOT_QUALIFIED',B_started=False,release_permitted=False));return
        Q,X,targets,floor,guard_sha=make_guard(core,nr,panel,post,emit);saved=core.export_runtime_state();anchor=owner_stamp(core,nr,panel,gate,asset_sha);side=tuple(frozenset(r)for r in gate.rows);rng=(torch.get_rng_state().clone(),random.getstate(),np.random.get_state());require(nr.data_sha256(saved)==anchor.raw_owner,'exact genuine acquired A snapshot')
        def restore():
            core.load_runtime_state(saved,remove_missing_attributes=True);torch.set_rng_state(rng[0]);random.setstate(rng[1]);np.random.set_state(rng[2]);gate.rows=[set(r)for r in side];require(owner_stamp(core,nr,panel,gate,asset_sha)==anchor,'exact raw whole acquired owner/W/clock/RNG/chemistry/bank/Mesh/source lease restore')
        emit(dict(stage='v17_same_A_anchor',owner=anchor.__dict__,old_guard_sha=guard_sha,old_source_instances=list(A),actual_A_previously_exact=24,raw_strict_parity_waived=False))
        slots=actual_slot_map(panel,rows,aq);lookup=lambda lesson,pos:slots[(lesson,pos)];ref=[];starttick=anchor.tick
        # Independent actual stock ordinary B calibration; never candidate results.
        try:
            for i in (1,2,3):
                ks=tuple(l.source_sha for l in panel.lessons if l.wave==i);factory=lambda cb:Observed(core.spiking_language_loop,Q,'stock',emit,cb,lookup)
                t,wr,lg=train_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,ks,aq+i,'source_cue',emit,guard,factory,calibration=True)
                for z in wr:
                    sl=slots[(z['lesson'],z['position'])];require(sl.index==len(ref),'exact independent actual reference slot chronology');ref.append(Reference(sl,z['actual_applied'],z['scored'],z['receipt_sha']))
            require(len(ref)==192,'complete stock reference');cal_ticks=int(core.chemistry.tick)-starttick;emit(dict(stage='v17_stock_reference',slots=[dict(index=r.slot.index,source_sha=r.slot.source_sha,lesson=r.slot.lesson,position=r.slot.position,phase=r.slot.phase,teacher_sha=r.slot.teacher_sha,stock_actual=r.stock_actual,eventful=r.eventful,audit_sha=r.audit_sha)for r in ref],actual_physical_ticks=cal_ticks,no_candidate_observations=True))
        finally:restore()
        outcomes={};first={}
        for mode in ARMS:
            guard();restore();source_mode,phase_mode=mode.split('__');arm='phase_capped'if phase_mode=='phase_slack'else'sham_capped';budget=BudgetBridge(ref);checkpoints={};allw=[];first_source=None
            try:
                for i in (1,2,3):
                    ks=tuple(l.source_sha for l in panel.lessons if l.wave==i);factory=lambda cb:Observed(core.spiking_language_loop,Q,arm,emit,cb,lookup,X=X,targets=targets,floor=floor,budget=budget)
                    t,wr,lg=train_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,ks,aq+i,source_mode,emit,guard,factory)
                    allw+=list(wr)
                    if i==1:first_source=next(z for z in lg if z['stage']=='v17_source_selected')
                    # No terminal held B reads until the final checkpoint.
                    ca=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,f'{mode}-B{i}-A',True,asset_sha)
                    cb=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,panel.Btrain+(panel.Bheld if i==3 else()),source_mode,emit,guard,f'{mode}-B{i}-B',True,asset_sha);checkpoints[i]=dict(A={k:v['exact']for k,v in ca.items()},B={k:v['exact']for k,v in cb.items()})
                z=budget.summary();require(len(allw)==192,'actual all teacher receipts');final=owner_stamp(core,nr,panel,gate,asset_sha);unknown=[]
                for k in panel.unknown:
                    s=legacy[k];st=owner_stamp(core,nr,panel,gate,asset_sha);refused=False
                    try:
                        with gate.scope(),NativeSourceScope(core,gate,[s],witnesses,source_mode,emit,training=False,wave=0,allow_known_rowless_read=True,experimental_token=EXPERIMENT_TOKEN,instances=instances).scope()as sc:sc._source(s.prompt)
                    except (RuntimeError,ValueError)as e:
                        require(str(e) in ('exact known refs and literal source occurrence','exact current enrolled source; unknown scoped request refuses before native prep'),'unknown refusal reason must be actual source authority, not generic failure');refused=True
                    require(refused and owner_stamp(core,nr,panel,gate,asset_sha)==st,'exact unknown scoped request refusal before native cleanup');unknown.append(k)
                first[mode]=dict(source=first_source,writer=allw[0]);last=checkpoints[3];strata={k:dict(n=len(panel.groups[k]),exact=sum(last['B'][x]for x in panel.groups[k]))for k in ('B_pair','B_grammar','B_both')};paired={}
                for k in strata:
                    groups={}
                    for src in panel.groups[k]:
                        y=panel.sources[src];groups.setdefault((y.ordered_refs,y.grammar),[]).append(src)
                    paired[k]=dict(n=len(groups),both_exact=sum(all(last['B'][u]for u in vv)for vv in groups.values()))
                outcomes[mode]=dict(temporal_dose=z,tick_envelope=final.tick-anchor.tick,reference_ticks=cal_ticks,checkpoints=checkpoints,A_old_exact=sum(last['A'].values()),B_held_exact=sum(last['B'][k]for k in panel.Bheld),B_held_strata=strata,B_held_paired=paired,A_old_instance_retention={k:[checkpoints[j]['A'][k]for j in (1,2,3)]for k in A},joint_strict_A_all_checkpoints_B_all_held=all(checkpoints[j]['A'][k]for j in (1,2,3)for k in A)and all(last['B'][k]for k in panel.Bheld),unknown_refused=unknown,final_owner=final.__dict__)
                emit(dict(stage='v17_actual_arm_terminal',arm=mode,outcome=outcomes[mode]))
            finally:restore();emit(dict(stage='v17_actual_arm_restore',arm=mode,owner=anchor.__dict__,exact=True))
        # Same source-mode phase partners before intervention must be exact;
        # actual q base across source modes, distinct delivered cue; no waiver.
        source=[first[k]['source']for k in ARMS];wr=[first[k]['writer']for k in ARMS]
        cue=all(x['base']['raw_sha']==source[0]['base']['raw_sha']for x in source)and all(source[i]['delivered']['raw_sha']==source[j]['delivered']['raw_sha']and source[i]['postcleanup']['raw_sha']==source[j]['postcleanup']['raw_sha']for i,j in ((0,2),(1,3)))and source[0]['delivered']['raw_sha']!=source[1]['delivered']['raw_sha']
        partner=all(all(wr[i][k]==wr[j][k]for k in ('read','scores','ordinary_error','ticks','W_before','update_before','source_cue_receipt','physical_teacher_receipt','scored'))for i,j in ((0,2),(1,3)))
        from temporal_dose_v18 import tolerance
        path=all(v['temporal_dose']['qualified']and v['temporal_dose']['event_mask_match']and v['tick_envelope']==cal_ticks for v in outcomes.values());spreads=[]
        for i in range(192):
            ss=[outcomes[m]['temporal_dose']['slots'][i]for m in ARMS];target=ss[0]['target'];pt=ss[0]['target_prefix'];require(all(x['target']==target and x['target_prefix']==pt and x['phase']==ss[0]['phase']for x in ss),'same fixed independent real per-slot calibration target')
            spread=max(x['applied']for x in ss)-min(x['applied']for x in ss);pref=max(x['actual_prefix']for x in ss)-min(x['actual_prefix']for x in ss);matched=spread<=tolerance(target)and pref<=tolerance(pt);spreads.append(dict(index=i,phase=ss[0]['phase'],target=target,spread=spread,target_prefix=pt,prefix_spread=pref,matched=matched));path=path and matched
        qualified=cue and partner and path
        interaction=None if not qualified else {k:outcomes[ARMS[3]][k]-outcomes[ARMS[1]][k]-outcomes[ARMS[2]][k]+outcomes[ARMS[0]][k]for k in ('A_old_exact','B_held_exact')}
        emit(dict(stage='terminal',status='COMPLETE_MATCHED_NATIVE_FACTORIAL'if qualified else'COMPLETE_UNQUALIFIED_NATIVE_FACTORIAL',first_source_exact_pair=cue,first_teacher_exact_pair=partner,strict_temporal_dose_and_event_mask=path,actual_slot_prefix_spreads=spreads,actual_same_A_owner=owner_stamp(core,nr,panel,gate,asset_sha)==anchor,interaction_counts=interaction,outcomes=outcomes,release_permitted=False,wall=time.monotonic()-start))
    finally:core.close()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',required=True,type=Path);ap.add_argument('--assets',required=True,type=Path);ap.add_argument('--donor',required=True,type=Path);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--verify-only',action='store_true');ap.add_argument('--out',type=Path);ap.add_argument('--seconds',type=int,default=7200);a=ap.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();p=pins();donor=load_donor(a.donor);observed=observed_scope_class(donor);rn.ar.source(a.repo,a.assets)
    if a.verify_only:
        from salience_fixture_v9 import Fixture
        require(a.out is None,'verify-only no owner/output');f=Fixture(a.repo,a.assets/'data/gpt2',seed=a.seed);panel=build_panel(f.tokenize);r=json.loads((HERE/'results_v17/source_registry.json').read_text());require(panel.source_registry_sha==r['source_registry_sha'],'exact frozen public GPT2 source registry')
        print(json.dumps(dict(stage='V17A_NATIVE_HARNESS_PREFLIGHT_PASS',sources=len(panel.sources),B_lessons=len(panel.lessons),B_slots=len(panel.slots),source_registry_sha=panel.source_registry_sha,donor_update_source_sha=observed.original_update_sha,phase_update_source_sha=observed.edited_update_sha,pins=len(p),native_owner_created=False,native_activation=False,qualification_pins=len(APPROVED_QUALIFICATION_PINS)),sort_keys=True));return
    # No actual owner created before all independent prerequisites pinned.
    token=verify_activation();require(a.out is not None,'unique actual receipt path');written=0
    with a.out.open('xb')as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=3)as g:
        def emit(r):
            nonlocal written
            b=(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();written+=len(b);require(written<=3*1024**3,'bounded full native receipts');g.write(b);g.flush()
        try:run_native(a,emit,token)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),release_permitted=False,discarded_disposable_owner=True));raise
if __name__=='__main__':main()
