#!/usr/bin/env python3
"""Prospective ordinary B192→A96 on exact V17f panel, no active W/phase.
Fixed exposed3719 reverse order; strict current acquisition gate, no fallback.
"""
from run_stock_retention_v17f import *
# HERE inherited from original V17f is engineering. Separate new research files.
RD=Path(__file__).resolve().parent;ENG=RD.parent/'blue_hmce_engineering';ROOT=RD.parents[2]
assert FIXED==3719
GROUPS=('A_train','A_grammar','B_train','B_pair','B_grammar','B_both')

def fixed_B_extended(panel,w):
    require(type(w)is int and 1<=w<=6,'fixed six reverse B waves')
    B=panel.Btrain;k=tuple(B[(i+3*w+5*j)%16]for j in range(2)for i in range(16))
    require(len(k)==32 and all(k.count(s)==2 for s in B),'exact reverse 2x16 Btrain per wave')
    if w<=3:require(k==fixed_B(panel,w),'first three exact original Panel B lessons')
    return k

def fixed_A_reverse(panel,w):
    require(type(w)is int and 1<=w<=3,'fixed three reverse A waves')
    return fixed_A_extended(panel,w)

def compact(panels):
    """Retain minimal decision fields; FULL actual raw panels are streamed first."""
    return {k:dict(source_instance_sha=r['source_instance_sha'],category=r['category'],exact=r['exact'],expected=r['expected'],actual={j:r['actual'][j]for j in ('decision_ids','learned_eos','eventless_decisions','observed_output')},ranks=[{j:x.get(j)for j in ('eventful','winner','position')}for x in r['ranks'][:1]],owner=r['owner'])for k,r in panels.items()}

def read_row(panel,k,pre,post):
    x,y=pre[k],post[k];target=panel.targets[k].tokens[0];require(x['source_instance_sha']==y['source_instance_sha']==k and x['expected']==y['expected']==list(panel.targets[k].tokens)and x['category']==y['category']==panel.sources[k].category,'exact paired original source and independent scoring table')
    def ev(z):return bool(z['ranks']and z['ranks'][0]['eventful'])
    f0,f1=ev(x),ev(y);w0=x['ranks'][0]['winner']if f0 else None;w1=y['ranks'][0]['winner']if f1 else None;a,b=bool(x['exact']),bool(y['exact']);require(not a or f0 and x['actual']['decision_ids']==x['expected']and x['actual']['learned_eos'],'genuine exact prior content+natural EOS');require(not b or f1 and y['actual']['decision_ids']==y['expected']and y['actual']['learned_eos'],'genuine exact posterior content+natural EOS')
    return dict(source=k,category=x['category'],exact_pre=a,exact_post=b,retained=a and b,old_lost=a and not b,strict_new=f0 and w0!=target and not a and b,unavailable_to_exact=not f0 and b,onset_correct_to_exact=f0 and w0==target and not a and b,eventful_first_pre=f0,eventful_first_post=f1,first_correct_pre=f0 and w0==target,first_correct_post=f1 and w1==target,natural_eos_pre=x['actual']['learned_eos'],natural_eos_post=y['actual']['learned_eos'],decision_pre=x['actual']['decision_ids'],decision_post=y['actual']['decision_ids'])

def total(rr):
    return dict(n=len(rr),pre_exact=sum(z['exact_pre']for z in rr),post_exact=sum(z['exact_post']for z in rr),retained=sum(z['retained']for z in rr),old_lost=sum(z['old_lost']for z in rr),strict_new=sum(z['strict_new']for z in rr),unavailable_to_exact=sum(z['unavailable_to_exact']for z in rr),onset_correct_to_exact=sum(z['onset_correct_to_exact']for z in rr),pre_eventful=sum(z['eventful_first_pre']for z in rr),post_eventful=sum(z['eventful_first_post']for z in rr),pre_first_correct=sum(z['first_correct_pre']for z in rr),post_first_correct=sum(z['first_correct_post']for z in rr),pre_eos=sum(z['natural_eos_pre']for z in rr),post_eos=sum(z['natural_eos_post']for z in rr))

def B_checkpoint(panel,pre,post):
    B=panel.Btrain+panel.Bheld;require(len(pre)==len(post)==48 and set(pre)==set(post)==set(B),'complete B48 chronological checkpoint, no subset')
    rr=[read_row(panel,k,pre,post)for k in B];return dict(B=total(rr),B_held=total([r for r in rr if r['category']!='B_train']),strata={g:total([r for r in rr if r['category']==g])for g in GROUPS[2:]},rows=rr,strict_current_B48=all(r['exact_post']for r in rr)and not all(r['exact_pre']for r in rr),no_schedule_adaptation=True)

def reverse_transition(panel,B_before,B_after,A_before,A_after):
    B=panel.Btrain+panel.Bheld;A=panel.A;require(len(B_before)==len(B_after)==48 and set(B_before)==set(B_after)==set(B)and len(A_before)==len(A_after)==24 and set(A_before)==set(A_after)==set(A),'complete old B48/new A24 same source inventories')
    require(all(x['exact']for x in B_before.values()),'no conditional partial old B retention pool')
    br=[read_row(panel,k,B_before,B_after)for k in B];ar=[read_row(panel,k,A_before,A_after)for k in A];return dict(B=total(br),A=total(ar),old_B_retention_exact=sum(x['retained']for x in br),B_held=total([r for r in br if r['category']!='B_train']),A_held=total([r for r in ar if r['category']!='A_train']),strata={g:total([r for r in br+ar if r['category']==g])for g in GROUPS},rows=br+ar,active_phase=False,active_factorial=False,causal_candidate_comparison=False,independent_seed_replication=False)

def passive_B_guard(core,nr,panel,B,emit):
    """Mirror old V17f passive train-read reserve, no writer or actuator.
    Only actual acquired Btrain16 content+native STOP committed reads.
    Static projector reserve explicitly separate from actual native scores.
    """
    X=[];ts=[];sources=[];rr=[];positions=[]
    for key in panel.Btrain:
        p=B[key];require(p['exact']and p['source_instance_sha']==key and p['category']=='B_train'and p['literal_source_scope_authority']and not p['teacher_forced']and not p['target_output_authority'],'old B TRAIN exact actual free response prerequisite')
        q=[x for x in p['source_receipts']if x['stage']=='v17_source_selected'];require(len(q)==1 and not q[0]['foreign_fallback']and q[0]['source_instance_sha']==key and q[0]['selected_row'] is not None and p['learned_row_authority'],'actual old Btrain singleton source row authority')
        require(len(p['ranks'])==2 and [x['position']for x in p['ranks']]==[0,1] and [x['prefix']for x in p['ranks']]==[[],[panel.targets[key].tokens[0]]],'actual content then natural STOP prefix')
        z=selected_reader(core,nr,p);require(len(z)==2,'actual native two committed eventful reads')
        for i,(a,h0)in enumerate(z):X.append(a);ts.append(panel.targets[key].tokens[i]);sources.append(key);rr.append(h0);positions.append(i)
    require(len(X)==32 and len(set(sources))==16,'exact Btrain16x2 guard reads, no held fit')
    a=np.stack(X).astype(np.float32);require(np.isfinite(a).all(),'finite actual B guard read');_,sv,V=np.linalg.svd(a.astype(np.float64),full_matrices=False);rank=int((sv>sv[0]*1e-6).sum());require(rank>0,'nonempty actual train-only passive B read span');Q=torch.from_numpy(V[:rank,:].T.copy());x=torch.from_numpy(a);t=torch.tensor(ts,dtype=torch.long);scores=(x@core.spiking_language_loop.w_projector).double();idx=torch.arange(len(t));good=torch.equal(scores.argmax(1),t);floor=.5*(scores[idx,t,None]-scores)
    if not good or not bool((floor>=0.).all()):
        emit(dict(stage='v17g_B_static_guard_refused',actual_old_B48=True,static_correct=int((scores.argmax(1)==t).sum()),n=len(t),source_instances=sources,actual_train_read_receipts=rr,X=receipt(x),target_columns_train_only=ts,static_score_sha=h(scores),pristine_W=h(core.spiking_language_loop.w_projector),guard_activated=False,static_margin_not_native_score_claim=True));return None
    z=dict(source_instances=sources,positions=positions,actual_train_read_receipts=rr,X=receipt(x),basis=receipt(Q),margin_reserve=receipt(floor),target_columns_train_only=ts,rank=rank,heldout_fit=False,pristine_W=h(core.spiking_language_loop.w_projector),static_score_sha=h(scores));z['guard_sha']=sha(canon(z));emit(dict(stage='v17g_B_passive_guard',**z,guard_activated=False,static_margin_not_native_score_claim=True));return z['guard_sha']

def run(a,emit,prior):
    kit=rn.ar.source(a.repo,a.assets);torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=kit;torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(FIXED);np.random.seed(FIXED);torch.manual_seed(FIXED);start=time.monotonic()
    require(rn.ar.available()>=3145728,'bounded actual owner start')
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded actual B192→A96 ordinary reverse stock owner')
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=FIXED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    initial=None
    try:
        core.spiking_language_loop.ensure_tokens(list(range(VOCAB)));nr.check_vocab(core,list(range(VOCAB)));panel=build_panel(lambda raw:tokenize_actual(core,raw));require(panel.source_registry_sha==json.loads((ENG/'results_v17/source_registry.json').read_text())['source_registry_sha'],'exact frozen source roster')
        legacy,rows,instances=source_rows(panel);witnesses={s.source_id:expanded_witness(core,s)for s in legacy.values()};asset_sha=H({n:sha((a.assets/'data/gpt2'/n).read_bytes())for n in ('vocab.json','merges.txt')});gate=Gate(core,tuple(legacy.values()),'keyed',emit,capacity=128,key_fn=key,parse_fn=parse)
        off=json.loads((RD/'V17G_OFFLINE_PREFLIGHT.json').read_text());bs=[list(fixed_B_extended(panel,w))for w in range(1,7)];aa=[list(fixed_A_reverse(panel,w))for w in range(1,4)];require(off['registry']==panel.source_registry_sha and off['B_schedule']==bs and off['A_schedule']==aa and off['seed']==FIXED and off['teacher_table_sha']==panel.teacher_table_sha and off['teacher_scoring_only']=={k:dict(tokens=list(t.tokens),text=t.text)for k,t in panel.targets.items()},'exact frozen reverse source/ordinary teacher and schedule inventory')
        def snapshot():return (core.export_runtime_state(),owner_stamp(core,nr,panel,gate,asset_sha),tuple(frozenset(r)for r in gate.rows),torch.get_rng_state().clone(),random.getstate(),np.random.get_state())
        def restore(s):
            core.load_runtime_state(s[0],remove_missing_attributes=True);torch.set_rng_state(s[3]);random.setstate(s[4]);np.random.set_state(s[5]);gate.rows=[set(r)for r in s[2]];z=owner_stamp(core,nr,panel,gate,asset_sha)
            if z!=s[1]:emit(dict(stage='v17g_current_owner_restore_mismatch',expected=asdict(s[1]),actual=asdict(z),different=[k for k in asdict(z)if getattr(z,k)!=getattr(s[1],k)],raw_parity_waived=False))
            require(z==s[1],'exact current native raw owner/W/clock/RNG/CA3/Mesh/source lease restore, no historical cache normalization');return z
        def terminal(status,**kw):
            restore(initial);emit(dict(stage='terminal',status=status,seed=FIXED,exact_original_restore=True,restored_owner=asdict(initial[1]),active_phase=False,active_factorial=False,release_permitted=False,wall=time.monotonic()-start,**kw))
        initial=snapshot();A=panel.A;B=panel.Btrain+panel.Bheld;require(initial[1].tick==0,'actual pristine reverse owner')
        emit(dict(stage='v17g_start',seed=FIXED,registry=panel.source_registry_sha,owner=asdict(initial[1]),prior=prior,B_schedule=bs,A_schedule=aa,B_native_waves=list(range(1,7)),A_native_waves=[7,8,9],B_eval=list(B),A_eval=list(A),fixed_B192_A96=True,conditional_prior_pool=False,active_phase=False,exposed_seed=True))
        B_pre=compact(panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,B,'source_cue',emit,guard,'B-pristine',True,asset_sha));require(len(B_pre)==48,'whole real B pristine panel')
        if all(z['exact']for z in B_pre.values()):terminal('B_PRISTINE_ALREADY_EXACT_NO_ACQUISITION_NO_A',B_acquired=False,A_started=False);return
        def train(keys,w,phase):
            def log(z):
                d=dict(z)
                if z['stage']=='v17d_A_passive_cap_chunk':d['stage']='v17g_'+phase+'_passive_cap_chunk'
                elif z['stage']=='v17d_A_wave_terminal':d['stage']='v17g_'+phase+'_wave_terminal'
                emit(d)
            return train_A_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,keys,w,log,guard)
        for w in range(1,7):
            train(fixed_B_extended(panel,w),w,'B')
            if w not in (3,6):continue
            tag='B'+str(32*w);p=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,B,'source_cue',emit,guard,tag,True,asset_sha);cp=B_checkpoint(panel,B_pre,compact(p));emit(dict(stage='v17g_B_checkpoint',tag=tag,lessons=w*32,owner=asdict(owner_stamp(core,nr,panel,gate,asset_sha)),**cp))
            if w==3:del p
        require(len(p)==48,'complete actual fixed B192 panel');ifpass=cp['strict_current_B48']
        if not ifpass:terminal('B192_NOT_STRICT_B48_NO_A',B_acquired=False,B_exact=cp['B']['post_exact'],A_started=False,B_strict_new=cp['B']['strict_new']);return
        before_guard=owner_stamp(core,nr,panel,gate,asset_sha)
        try:guard_sha=passive_B_guard(core,nr,panel,p,emit)
        except (ValueError,RuntimeError)as e:
            emit(dict(stage='v17g_B_native_passive_guard_refused',reason=str(e),guard_activated=False,actual_old_B48=True));terminal('B48_ACQUIRED_PASSIVE_GUARD_NOT_QUALIFIED_NO_A',B_acquired=True,B_exact=48,A_started=False);return
        require(owner_stamp(core,nr,panel,gate,asset_sha)==before_guard,'passive B guard no actual owner change')
        if guard_sha is None:terminal('B48_ACQUIRED_PASSIVE_GUARD_NOT_QUALIFIED_NO_A',B_acquired=True,B_exact=48,A_started=False);return
        anchor=snapshot();require(anchor[1]==before_guard and anchor[1].tick==initial[1].tick+1920,'exact fresh current acquired B192 owner');B_before=compact(p);del p
        emit(dict(stage='v17g_B_anchor',owner=asdict(anchor[1]),guard_sha=guard_sha,guard_activated=False,strict_B48=True,static_margin_not_native_score_claim=True,conditional_prior_pool=False))
        A_before=compact(panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A-before',True,asset_sha))
        try:restore(anchor)
        except ValueError as e:
            if str(e)!='exact current native raw owner/W/clock/RNG/CA3/Mesh/source lease restore, no historical cache normalization':raise
            terminal('B_CURRENT_RAW_RESTORE_NO_GO',B_acquired=True,B_exact=48,A_started=False);return
        for w in (1,2,3):train(fixed_A_reverse(panel,w),6+w,'A')
        end=owner_stamp(core,nr,panel,gate,asset_sha);B_after=compact(panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,B,'source_cue',emit,guard,'B-after-A96',True,asset_sha));A_after=compact(panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A96',True,asset_sha));require(owner_stamp(core,nr,panel,gate,asset_sha)==end and end.tick==anchor[1].tick+960,'same actual A96 terminal owner and exact evaluation rollback')
        result=reverse_transition(panel,B_before,B_after,A_before,A_after);emit(dict(stage='v17g_actual_terminal_BA',owner=asdict(end),**result))
        restore(anchor);emit(dict(stage='v17g_B_anchor_restored',owner=asdict(anchor[1]),exact=True));terminal('ACTUAL_ORDINARY_B192_A96_COMPLETE',B_acquired=True,B_exact=48,A_started=True,B_retained=result['B']['retained'],A_post_exact=result['A']['post_exact'],A_strict_new=result['A']['strict_new'],A_held=result['A_held'],actual_A_training_ticks=960)
    finally:core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--donor',type=Path,required=True);p.add_argument('--verify-only',action='store_true');p.add_argument('--run-mechanism-only',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--seconds',type=int,default=2400);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();a.donor=a.donor.resolve();require(1<=a.seconds<=2400,'fixed maximum reverse owner wall 2400s')
    v17b_pins();prior=prerequisite_receipts();pin=json.loads((RD/'V17G_SOURCE_PINS.json').read_text())
    for k,v in pin.items():require(sha((ROOT/k).read_bytes())==v,'exact frozen reverse ordinary source '+k)
    load_donor(a.donor);rn.ar.source(a.repo,a.assets)
    if a.verify_only:
        require(not a.run_mechanism_only and a.out is None,'verification no owner');from salience_fixture_v9 import Fixture
        f=Fixture(a.repo,a.assets/'data/gpt2',seed=FIXED);p0=build_panel(f.tokenize);require(p0.source_registry_sha==json.loads((ENG/'results_v17/source_registry.json').read_text())['source_registry_sha'],'exact source registry');off=json.loads((RD/'V17G_OFFLINE_PREFLIGHT.json').read_text());require(off['registry']==p0.source_registry_sha and off['B_schedule']==[list(fixed_B_extended(p0,w))for w in range(1,7)]and off['A_schedule']==[list(fixed_A_reverse(p0,w))for w in range(1,4)],'exact frozen reverse schedule');print(json.dumps(dict(stage='V17G_REVERSE_STOCK_PREFLIGHT',seed=FIXED,sources=len(p0.sources),pins=len(pin),B192=192,A96=96,B_eval=len(p0.Btrain+p0.Bheld),A_eval=len(p0.A),native_owner_created=False,active_phase=False,active_factorial=False,conditional_prior_pool=False),sort_keys=True));return
    require(a.run_mechanism_only and a.out is not None,'explicit assigned single owner slot ordinary reverse retention')
    with a.out.open('xb')as handle,gzip.GzipFile(filename='',mode='wb',fileobj=handle,mtime=0,compresslevel=3)as g:
        n=0
        def emit(z):
            nonlocal n
            r=(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();n+=len(r);require(n<=1024**3,'bounded raw receipts');g.write(r);g.flush()
        try:run(a,emit,prior)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),active_phase=False,active_factorial=False,release_permitted=False,disposable_owner_discarded=True));raise
if __name__=='__main__':main()
