#!/usr/bin/env python3
"""Prospective native hidden-label acquisition, fresh seed. No owner in verify-only."""
from __future__ import annotations
import argparse,base64,contextlib,functools,hashlib,json,random,resource,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
for p in (BASE/'next_native',BASE/'blue_hmce_native',HERE):sys.path.insert(0,str(p))
import run_native as rn
from acquisition_v12 import AcquisitionScope,ResidualModel,Join,h,vec,enc
from parity_metadata_v12b import training_parity_fingerprint
from native_read_v11 import bpe_from_actual
from compact_v7 import compact_inventory,badge_component_plan,BADGES
from crossed_v7 import parse,pair_group
from typed_geometry import require,sha,canon
SEED=3601;EOS=50256

def source_inventory():
    srcs=compact_inventory('badge');by={s.source_id:s for s in srcs}
    rows=[]
    for s in srcs:
        f=parse(s.raw);ref=f.participants[int(f.query_marker.text(s.raw)=='recipient')].identity.text(s.raw)
        teacher=BADGES.get(ref)
        require(teacher is None or teacher.encode()not in s.raw,'arbitrary hidden badge absent from literal input')
        rows.append(dict(key=s.source_id,prompt=s.prompt,raw_sha=s.digest,source_split=s.split,category=s.category,ref=ref,response=teacher,
                         group=pair_group(s.raw),split='train'if s.split in ('fit','cal')else'heldout'))
    direct=[]
    for d in badge_component_plan()['rows']:
        direct.append(dict(key=d['source_id'],prompt=d['raw'],raw_sha=d['raw_sha'],source_split=d['split'],category='direct_'+d['split'],
                           ref=d['ref'],response=d['teacher_only_response'],split='train'if d['split']=='train'else'heldout'))
    require(len(rows)==80 and len(direct)==32 and len({r['prompt']for r in rows+direct})==112,'exact source family separation')
    require(all(r['response']is not None for r in rows if r['split']=='train')and sum(r['response']is None for r in rows)==4,'unknown refs no target')
    return by,rows,direct

def freeze(tokenize,decode,rows):
    for r in rows:
        ids=tuple(tokenize(r['prompt']));out=tuple(tokenize(r['response']))if r['response']is not None else()
        require(ids and EOS not in ids and (r['response']is None or len(out)==1 and decode(out).strip()==r['response']),'native exact single arbitrary badge BPE')
        require(not out or out[0]not in ids,'teacher token ID absent from literal BPE')
        r.update(prompt_ids=ids,response_ids=out)
    require(len({r['prompt_ids']for r in rows})==len(rows),'distinct frozen native BPE source')
class BareScope:
    """No _learn_token installation, ordinary native learn via ar.train's exact caller."""
    def __init__(self):self.mode='bare_stock';self.rows=[];self.patched_sha='none';self.current=None
    def __enter__(self):return self
    def __exit__(self,*_):return False
    @contextlib.contextmanager
    def teacher(self,out,target,position,lesson_id,mod):
        require(self.current is None,'one bare teacher')
        self.current=(out,target,position,lesson_id)
        try:yield self
        finally:self.current=None
    def result(self,r):
        require(self.current is not None,'bare teacher result')
        _,target,pos,lesson=self.current
        self.rows.append(dict(position=pos,teacher_target=target,lesson_id=lesson,scored=r.get('loss_status')=='scored',loss_status=r.get('loss_status'),w_applied=float(r.get('readout_applied_delta_norm',0.))))
@contextlib.contextmanager
def exact_source_scope(core,scope,rows,by,emit):
    lookup={r['prompt']:r for r in rows};old=core._prepare_language_query
    @functools.wraps(old)
    def prepare(prompt,q,*a,**kw):
        r=lookup.get(prompt);require(r is not None and prompt.encode()==by[r['key']].raw,'exact actual training source')
        s=by[r['key']];b=bpe_from_actual(core,s);require(b.token_ids==r['prompt_ids'],'exact actual training BPE')
        out=old(prompt,q,*a,**kw);scope.prepared(s,b.token_ids)
        emit(dict(stage='v12_actual_prepare',source=s.source_id,source_sha=s.digest,bpe_sha=b.digest,token_ids=b.token_ids,
                  raw_q_sha=h(q),actual_selected_q_sha=h(out[0]),poles=[h(p)for p in out[1]],
                  native_selected_rows_telemetry=list(core.last_selected_ca3_pole_indices),address_authority=False))
        return out
    with rn.ar.hook(core,'_prepare_language_query',prepare):yield
def train(core,Pair,rs,wave,mode,by,emit,guard,model=None,cap=None):
    if mode=='bare_stock':scope=BareScope();ctx=contextlib.nullcontext()
    else:
        scope=AcquisitionScope(core.spiking_language_loop,mode,{f'wave{wave}-{i}-{r["key"]}':by[r['key']]for i,r in enumerate(rs)},model=model,cap=cap)
        ctx=exact_source_scope(core,scope,rs,by,emit)
    with ctx:tr=rn.ar.train(core,Pair,rs,wave,scope,emit,guard)
    return tr,scope.rows
def panel(core,rs,ids,nr,observe,GenerationCase,score_raw,tag,emit,guard):
    import torch
    pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);out={}
    with nr.ExternalEvaluationBackupCache()as cache:
        for x in rs:
            guard();before=int(core.chemistry.tick);want=list(x['response_ids'])+[EOS]if x['response']is not None else[]
            ref=GenerationCase(x['key'],str(x.get('group',x['ref'])),x['prompt'],(x['response']or'diagnostic-only',))
            with core.evaluation_context(external_backup_cache=cache):
                with rn.cap.observe_source(core,'stock')as events,observe(core,want,ids,1)as(ranks,receipts):
                    gen=core.pure_neural_generate_response(x['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
                end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True)
                actual=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=50257);actual.update(check)
            require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before,'read-only exact owner/W/tick rollback')
            exact=(actual['decision_ids']==want and actual['learned_eos']and actual['eventless_decisions']==0 and actual['observed_output'].strip()==x['response'])if want else None
            # Native cap may show multiple attempted components. Join only the actual
            # committed first read with independent native rank feature fingerprint.
            first=None
            if ranks and ranks[0]['eventful']:
                for e in events:
                    if e['stage']!='decoder_component'or e['pos']!=0 or e['prefix']!=[]:continue
                    a=np.frombuffer(base64.b64decode(e['read']['b64']),dtype='<f4').copy()
                    t=torch.from_numpy(a)
                    if nr.data_sha256(t)==ranks[0]['feature_sha256']:
                        first=dict(read_b64=e['read']['b64'],read_sha=e['read']['sha256'],phase_tick=e['tick'],receipt_sha=sha(canon({'event':e,'rank':ranks[0],'receipt':receipts[0],'source':x['raw_sha'],'owner':pin})))
                require(first is not None,'actual first committed read cap/native rank join')
            r=dict(stage='panel',tag=tag,key=x['key'],raw_sha=x['raw_sha'],source_split=x['source_split'],category=x['category'],ref=x['ref'],expected=want if want else None,
                   exact=exact,actual=actual,ranks=ranks,receipts=receipts,events=events,first_read=first,owner=pin,W=w,tick=before)
            emit(r);out[x['key']]=r
    return out
def paired_same_owner(core,Pair,rs,ids,nr,observe,GenerationCase,score_raw,by,snapshot,restore,emit,guard,tag,wave0):
    """Same exact starting owner: free read, rollback, ordinary teacher,
    capture first validated prediction before W writer, rollback. Training
    policy flags differ; no extra inference during a teacher credit session.
    """
    import torch
    free=panel(core,rs,ids,nr,observe,GenerationCase,score_raw,tag+'-free',emit,guard)
    all_wr=[]
    for i,x in enumerate(rs):
        restore(snapshot);before=int(core.chemistry.tick)
        require(nr.digest(core)==free[x['key']]['owner']==snapshot[1] and free[x['key']]['tick']==before,'identical before-owner teacher/free')
        local=[]
        def rec(r):local.append(r);emit(dict(r,arm=tag+'-teacher',paired_source=x['key']))
        train_flag_before=bool(core.life.cfg.language_full_window)
        with rn.cap.observe_source(core,'stock')as te:
            tr,wr=train(core,Pair,[x],wave0+i,'stock_observe',by,rec,guard)
        require(len(wr)==2 and wr[0]['position']==0,'single ordinary teacher lesson with first phase')
        all_wr+=wr
        t=wr[0];f=free[x['key']]
        # The cap observer joined actual read object before first writer callback.
        c=[r for r in te if r['stage']=='decoder_component'and r['pos']==0 and r['prefix']==[]]
        train_read_verified=bool(t['scored']and c and any(r['read']['sha256']==t['teacher_read_sha']for r in c))
        if t['scored']:require(train_read_verified,'teacher cap pre-write read exact')
        tp=[r for r in te if r['stage']=='physical'and r['tick']<=t['ticks'][-1]]
        fp=[r for r in f['events']if r['stage']=='physical'and r['tick']<=f['receipts'][0]['tick_after']]
        tc=[r for r in te if r['stage']=='selected_query'];fc=[r for r in f['events']if r['stage']=='selected_query']
        require(len(tc)==len(fc)==1,'actual same-source selected q')
        comp=[]
        for a,b in zip(tp,fp):
            def cs(k):
                xa=np.frombuffer(base64.b64decode(a[k]['b64']),dtype='<f4');xb=np.frombuffer(base64.b64decode(b[k]['b64']),dtype='<f4')
                return float(xa@xb/max(1e-12,float(np.linalg.norm(xa)*np.linalg.norm(xb))))if xa.shape==xb.shape else None
            comp.append(dict(train_tick=a['tick'],free_tick=b['tick'],train_prep=a['prep'],free_prep=b['prep'],train_position=a['position'],free_position=b['position'],
                exact_input=a['input']['sha256']==b['input']['sha256'],exact_mesh=a['mesh']['sha256']==b['mesh']['sha256'],exact_router=a['router']['sha256']==b['router']['sha256'],exact_weights=a['weights']['sha256']==b['weights']['sha256'],
                exact_active=a['active']==b['active'],mesh_cos=cs('mesh'),input_cos=cs('input')))
        # Pre-first-write teacher receipt is anchored to same full W. This proves
        # equality of starting owner, not that train and free policy are identical.
        require(t['w_before']==snapshot[2],'actual first teacher before W equals common owner')
        restore(snapshot)
        emit(dict(stage='v12_same_owner_pair',tag=tag,source=x['key'],source_sha=x['raw_sha'],starting_owner=snapshot[1],starting_W_raw=snapshot[2],same_owner_restore=True,
                  native_query_equal=tc[0]['q']['sha256']==fc[0]['q']['sha256'],native_poles_equal=tc[0]['poles']==fc[0]['poles'],teacher_cap_before_write_join=train_read_verified,
                  teacher_read_sha=t.get('teacher_read_sha'),free_read_sha=f['first_read']['read_sha']if f['first_read']else None,
                  actual_teacher_ticks=t['ticks'],teacher_physical_first=tp,free_physical_first=fp,physical_ordinal_comparisons=comp,
                  teacher_observed=te,teacher_full_window=True,initial_full_window=train_flag_before,free_release=True,free_recovery=1,teacher_recovery=0,teacher_first_writer_receipt=t['receipt_sha'],
                  training_and_free_policy_identical=False,teacher_training_updates_discarded=True))
    return all_wr,free

def joins(trainrows,train_receipts,freerows,by,emit):
    """Teacher read and free read actual phase=0, empty-prefix; score contrast separately."""
    D={r['source']:r for r in train_receipts if r['position']==0}
    out=[]
    for x in trainrows:
        t=D[x['key']];f=freerows[x['key']];s=by[x['key']]
        require(t['source_sha']==f['raw_sha']==s.digest,'exact joined teacher/free source bytes')
        if not (t['scored']and f['first_read']is not None):
            emit(dict(stage='v12_source_join_refusal',source=s.source_id,teacher_eventful=t['scored'],free_eventful=f['first_read']is not None));continue
        require(f['ranks'][0]['prefix']==[] and t['actual_phase']['onset']and t['position']==0,'actual first shared chronology')
        j=Join(s,0,base64.b64decode(t['teacher_read_b64']),base64.b64decode(f['first_read']['read_b64']),t['receipt_sha'],f['first_read']['receipt_sha'])
        require(sha(j.teacher_read)==t['teacher_read_sha'] and sha(j.free_read)==f['first_read']['read_sha'],'exact joined raw read bytes')
        out.append(j)
        # Score comparison uses ordinary teacher only in audit, NEVER model fit.
        ts=np.frombuffer(base64.b64decode(t['scores_b64']),dtype='<f4');fs=np.frombuffer(base64.b64decode(f['ranks'][0]['score_f32_b64']),dtype='<f4')
        require(ts.shape==fs.shape==(50257,)and t['teacher_target']==x['response_ids'][0],'actual full vocab teacher/free score audit')
        ix=t['target_col'];other_mask=np.arange(len(ts))!=ix
        emit(dict(stage='v12_source_join',source=s.source_id,split=s.split,group=pair_group(s.raw),source_sha=s.digest,teacher_receipt=j.teacher_receipt,free_receipt=j.free_receipt,
                  teacher_read_sha=sha(j.teacher_read),free_read_sha=sha(j.free_read),teacher_ticks=t['ticks'],free_ticks=f['receipts'][0]['physical_frame_ticks'],
                  read_cos=float(np.dot(np.frombuffer(j.teacher_read,dtype='<f4'),np.frombuffer(j.free_read,dtype='<f4'))/max(1e-12,np.linalg.norm(np.frombuffer(j.teacher_read,dtype='<f4'))*np.linalg.norm(np.frombuffer(j.free_read,dtype='<f4')))),
                  teacher_target_margin=float(ts[ix]-ts[other_mask].max()),free_target_margin=float(fs[ix]-fs[other_mask].max()),teacher_target=x['response_ids'][0],
                  teacher_score_sha=t['scores_sha'],free_score_sha=f['ranks'][0]['score_f32_sha256'],fit_inputs='source+read only; scores excluded'))
    return out
def summary(out,eligible):
    d={}
    for r in out.values():d.setdefault(r['category'],[]).append(r)
    return {k:dict(n=len(v),exact=sum(z['exact']is True for z in v),eventful=sum(z['ranks'][0]['eventful']for z in v),
                   eligible_refs=sum(z['ref']in eligible for z in v if z['expected']is not None),
                   qualified_ref_exact=sum(z['exact']is True and z['ref']in eligible for z in v))for k,v in d.items()}
def direct_pass(rows):
    by={}
    for x in rows.values():by.setdefault(x['ref'],[]).append(x)
    return {k for k,v in by.items()if len(v)==2 and all(r['exact']is True for r in v)}
def pins():
    p=json.loads((HERE/'V12B_SOURCE_PINS.json').read_text())
    for k,v in p.items():require(sha((BASE/k).read_bytes())==v,'exact source pin '+k)
    return p
def run(a,emit):
    selected=pins();torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve())
    by,rows,direct=source_inventory()
    if a.verify_only:
        from salience_fixture_v9 import Fixture
        f=Fixture(a.repo.resolve(),a.assets.resolve()/'data/gpt2',seed=SEED)
        freeze(lambda p:f.tokenize(p.encode())[0],lambda ids:b''.join(bytes(f.tok._GPT2_BYTE_DECODER[c]for c in f.rev[i])for i in ids).decode(),rows+direct)
        print('V12_SOURCE_ASSET_RUNTIME_PASS',len(rows),len(direct));return
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    start=time.monotonic();require(rn.ar.available()>=3145728,'bounded owner start')
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded V12 fresh native owner')
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        freeze(core.encode_text,lambda ids:core.decode_tokens(list(ids)),rows+direct)
        tr=[r for r in rows if r['split']=='train'];held=[r for r in rows if r['split']=='heldout'];direct_train=[r for r in direct if r['split']=='train'];direct_held=[r for r in direct if r['split']=='heldout']
        # Actual source groups fixed and interleaved, not label-driven.
        groups=sorted({tuple(r['group'])for r in tr});buckets=[[r for r in tr if tuple(r['group'])==g]for g in groups]
        require(len(groups)==4 and all(len(g)==12 for g in buckets),'balanced train sources')
        schedule=[g[i]for i in range(12)for g in buckets];probe=[g[0]for g in buckets]
        def snap():return (core.export_runtime_state(),nr.digest(core),h(core.spiking_language_loop.w_projector),int(core.chemistry.tick),torch.get_rng_state().clone(),random.getstate(),np.random.get_state())
        def restore(s):
            core.load_runtime_state(s[0],remove_missing_attributes=True);torch.set_rng_state(s[4]);random.setstate(s[5]);np.random.set_state(s[6])
            require(nr.digest(core)==s[1]and h(core.spiking_language_loop.w_projector)==s[2]and core.chemistry.tick==s[3],'same exact owner/W/tick restore')
        initial=snap()
        emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,pins=selected,rows=rows,direct=direct,owner=initial[1],W=initial[2],tick=initial[3],
                  split='actual independent direct qualification; arbitrary hidden teacher labels only in ordinary teacher/eval',teacher_route_authority=False))
        parity=[]
        for mode in ('bare_stock','stock_observe'):
            restore(initial);local=[]
            def par_emit(r):local.append(r);emit(dict(r,arm='parity_'+mode))
            t,_=train(core,Pair,probe,1,mode,by,par_emit,guard)
            credit=[r for r in local if r['stage']=='native_pair_credit']
            f=training_parity_fingerprint(core.export_runtime_state(reuse_tensors=True,versions={}),[r['pair_id']for r in credit],nr.data_sha256)
            require(f['raw_owner']==nr.digest(core),'exact raw owner digest retained')
            p=dict(**f,W=h(core.spiking_language_loop.w_projector),ticks=t['physical_ticks'],native=t['native'],
                   pair_credit=[r['actual']for r in credit])
            parity.append(p);emit(dict(stage='passive_parity_arm',mode=mode,**p))
        keys=set(parity[0])-{'raw_owner','timestamps'}
        equal=all(parity[0][k]==parity[1][k]for k in keys)
        emit(dict(stage='passive_exact_parity',matched=equal,lessons=len(probe),only_normalized_paths=[r['path']for r in parity[0]['timestamps']],
                  normalized_signatures=[p['normalized_owner']for p in parity],raw_owner_signatures=[p['raw_owner']for p in parity],
                  mismatches=sorted(k for k in keys if parity[0][k]!=parity[1][k]),all_nontimestamp_state_including_rng_exact=equal))
        require(equal,'actual passive native teacher/writer parity changed outside reviewed wall clock timestamp')
        restore(initial)
        # Small same-pristine-owner physical read/teacher witness. Before any
        # persistent training; each teacher lesson is discarded after observation.
        phase_wr,phase_free=paired_same_owner(core,Pair,probe,ids,nr,observe,GenerationCase,score_raw,by,initial,restore,emit,guard,'pristine-phase',10)
        _phasejoins=joins(probe,phase_wr,phase_free,by,emit)
        if a.phase_witness_only:
            emit(dict(stage='terminal',status='PHASE_WITNESS_COMPLETE',actual_seed=SEED,pairs=len(probe),eventful_source_joins=len(_phasejoins),same_owner_restore=nr.digest(core)==initial[1],release_permitted=False));return
        del initial
        # Independently taught direct badge components. No new source geometry on these.
        for wave in (2,3):train(core,Pair,direct_train,wave,'bare_stock',by,lambda r:emit(dict(r,arm='direct_prior')),guard)
        dp=panel(core,direct_held,ids,nr,observe,GenerationCase,score_raw,'direct-prior',emit,guard)
        eligible=direct_pass(dp);emit(dict(stage='direct_gate',eligible_refs=sorted(eligible),all_refs=len(BADGES),transfer_only_if_eligible=True))
        # Exact same-owner source-only calibration. Eight predeclared rows per
        # independent source pair group; each normal teacher lesson restored.
        # Fit and CAL source groups remain disjoint. No held requests in this fit.
        cal_schedule=[g[i]for i in range(4,12)for g in buckets]
        require(len(cal_schedule)==32,'balanced calibration source design')
        base=snap()
        trc,fc=paired_same_owner(core,Pair,cal_schedule,ids,nr,observe,GenerationCase,score_raw,by,base,restore,emit,guard,'calibration-same-owner',20)
        J=joins(cal_schedule,trc,fc,by,emit)
        model=ResidualModel([by[r['key']]for r in tr],seed=SEED,dim=core.spiking_language_loop.d_features)
        del base
        cal=model.fit(J);emit(dict(stage='calibration_gate',fit_sha=model.fit_sha,report=cal,source_join_count=len(J),held_teacher_count=0))
        budgets=[r['raw_dose']for r in trc if r['scored']and r.get('optimizer_supported')and r['raw_dose']>0]
        if not budgets or min(budgets)<2e-4:
            emit(dict(stage='terminal',status='NOT_QUALIFIED_CAP',calibrated=cal['qualified'],direct_qualified_refs=sorted(eligible),owner=nr.digest(core),release_permitted=False));return
        cap=min(.05,.5*min(budgets));require(cap>=1e-4,'meaningful cap')
        # Common owner before experimental wave; no held geometry or teacher data in map.
        initial=snap();pre=panel(core,held,ids,nr,observe,GenerationCase,score_raw,'pre-experimental',emit,guard)
        seen=[r for i,r in enumerate(tr)if i%12>=8];require(len(seen)==16,'fixed seen representative')
        arms=('stock_observe','stock_matched','source_residual','source_deranged')if cal['qualified']else('stock_observe','stock_matched')
        outcomes={};dose={}
        for arm in arms:
            restore(initial)
            t,wr=train(core,Pair,schedule,60,arm,by,lambda r:emit(dict(r,arm=arm)),guard,model=model,cap=None if arm=='stock_observe'else cap)
            post=panel(core,seen+held+direct_held,ids,nr,observe,GenerationCase,score_raw,arm+'-post',emit,guard)
            outcomes[arm]=dict(summary=summary(post,eligible),retained_direct=sorted(eligible&direct_pass({k:v for k,v in post.items()if v['category']=='direct_held_direct'})),
                               native=t['native'],ticks=t['physical_ticks'],scored=t['scored'],active_residual=sum(r['candidate_status']=='qualified_source_residual'for r in wr))
            dose[arm]=[(r['lesson_id'],r['position'],r['scored'],r['actual_delta_norm'],r.get('raw_sufficient'),r['candidate_status'])for r in wr]
            emit(dict(stage='arm_terminal',arm=arm,outcome=outcomes[arm],dose=dose[arm],owner=nr.digest(core),W=h(core.spiking_language_loop.w_projector)))
        qualifies=False
        if cal['qualified']:
            aa=dose['stock_matched'];bb=dose['source_residual'];cc=dose['source_deranged'];require(len(aa)==len(bb)==len(cc),'matched teacher dose inventory')
            tol=2e-5+.002*cap
            qualifies=all(x[:2]==y[:2]==z[:2]and x[2]and y[2]and z[2]and x[4]and y[4]and z[4]and max(x[3],y[3],z[3])-min(x[3],y[3],z[3])<=tol and abs(x[3]-cap)<=tol for x,y,z in zip(aa,bb,cc))and outcomes['source_residual']['ticks']==outcomes['source_deranged']['ticks']==outcomes['stock_matched']['ticks']
        restore(initial)
        emit(dict(stage='terminal',status='COMPLETE'if cal['qualified']else'CAL_REFUSED_ACTIVE_CANDIDATE',actual_seed=SEED,cap=cap,cal_qualified=cal['qualified'],
                  direct_qualified_refs=sorted(eligible),source_residual_matched_comparison_eligible=qualifies,outcomes=outcomes,pre=summary(pre,eligible),
                  same_owner_restore=nr.digest(core)==initial[1],wall=time.monotonic()-start,release_permitted=False))
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',type=Path);p.add_argument('--seconds',type=int,default=2400);p.add_argument('--verify-only',action='store_true');p.add_argument('--phase-witness-only',action='store_true');a=p.parse_args()
    if a.verify_only:require(a.out is None,'verify-only no owner');run(a,print)
    else:
        require(a.out is not None,'full receipt required')
        with a.out.open('x')as file:
            written=[0]
            def emit(r):
                line=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';written[0]+=len(line.encode());require(written[0]<512*1024**2,'bounded raw receipts');file.write(line);file.flush()
            try:run(a,emit)
            except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),release_permitted=False));raise
