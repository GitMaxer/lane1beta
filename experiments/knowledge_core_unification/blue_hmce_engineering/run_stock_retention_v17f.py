#!/usr/bin/env python3
"""Prospective actual exposed3719 A192→B96 ordinary stock retention science.
No active phase, no candidate W. Exact historical A96/A192 free physical/W gate.
"""
from run_extended_stock_v17e import *
ACTUAL_A192_GZ='c5b23898135fe1bb196bc84e69289bbee35ca3530c863a2bb8127f01b7acc8a6'
def fixed_B(panel,w):
    require(type(w)is int and w in (1,2,3),'fixed logical B wave1-3')
    k=tuple(l.source_sha for l in panel.lessons if l.wave==w)
    require(len(k)==32 and all(k.count(s)==2 for s in panel.Btrain),'exact frozen ordinary B schedule')
    return k
def historical_A(path):
    require(sha(path.read_bytes())==ACTUAL_A192_GZ,'exact actual V17e archive')
    h={'A96':{},'A192':{}}
    with gzip.open(path,'rt')as f:
        for l in f:
            z=json.loads(l)
            if z.get('stage')=='v17_actual_free'and z.get('tag')in h:h[z['tag']][z['source_instance_sha']]=z
    require(all(len(v)==24 for v in h.values()),'actual complete both historical A checkpoints');return h
def compare_checkpoint(now,old):
    require(len(now)==len(old)==24 and set(now)==set(old),'same exact full source panel, no held filtering')
    def item(z):
        p=z['actual'];return dict(actual={k:p[k]for k in ('decision_ids','learned_eos','eventless_decisions','observed_output','physical_ticks')},full_scores=[(r['eventful'],r.get('score_f32_sha256'))for r in z['ranks']],physical_pin=[(r['tick'],r['input']['sha256'],r['mesh']['sha256'],r['spikes']['sha256'])for r in z['events']if r['stage']=='physical'],selected=[(r['selected_row'],r['actual_postcleanup_sha'],r['actual_precleanup_sha'])for r in z['source_receipts']if r['stage']=='v17_source_selected'],W=z['owner']['W'],exact=z['exact'])
    rows=[]
    for k,p in now.items():
        a=item(p);b=item(old[k]);dif=[f for f in a if a[f]!=b[f]];rows.append(dict(source=k,different=dif,exact=not dif))
    return dict(all_exact=all(r['exact']for r in rows),rows=rows,historical_raw_owner_equivalence_claim=False,actual_physical_pin_scope=True)
def score_transition(panel,A_before,A_after,B_before,B_after):
    require(len(A_before)==len(A_after)==24 and set(A_before)==set(A_after)==set(panel.A),'complete same old A instances' )
    B=panel.Btrain+panel.Bheld;require(len(B_before)==len(B_after)==48 and set(B_before)==set(B_after)==set(B),'complete B48 known baseline/post including all held strata')
    require(all(z['exact']for z in A_before.values()),'strict originally acquired A24')
    def row(k,pre,post):
        a,b=pre[k],post[k];aa,bb=a['actual'],b['actual'];target=panel.targets[k].tokens[0]
        def first(x):return bool(x['ranks']and x['ranks'][0]['eventful'])
        known_before=bool(a['exact']);known_after=bool(b['exact'])
        acquired=first(a) and a['ranks'][0]['winner']!=target and not known_before and known_after
        return dict(source=k,category=panel.sources[k].category,exact_pre=known_before,exact_post=known_after,eventful_first_pre=first(a),eventful_first_post=first(b),first_correct_pre=first(a)and a['ranks'][0]['winner']==target,first_correct_post=first(b)and b['ranks'][0]['winner']==target,natural_eos_pre=aa['learned_eos'],natural_eos_post=bb['learned_eos'],decision_pre=aa['decision_ids'],decision_post=bb['decision_ids'],strict_new=acquired,unavailable_pre=not first(a),unavailable_post=not first(b),retained=known_before and known_after)
    ar=[row(k,A_before,A_after)for k in panel.A];br=[row(k,B_before,B_after)for k in B]
    def total(r):return dict(n=len(r),pre_exact=sum(z['exact_pre']for z in r),post_exact=sum(z['exact_post']for z in r),strict_new=sum(z['strict_new']for z in r),retained=sum(z['retained']for z in r),post_eventful=sum(z['eventful_first_post']for z in r),post_first_correct=sum(z['first_correct_post']for z in r),post_eos=sum(z['natural_eos_post']for z in r),post_unavailable=sum(z['unavailable_post']for z in r))
    groups={g:total([r for r in ar+br if r['category']==g])for g in ('A_train','A_grammar','B_train','B_pair','B_grammar','B_both')}
    return dict(A=total(ar),B=total(br),strata=groups,old_A_retention_exact=sum(r['retained']for r in ar),B_held=total([r for r in br if r['category']!='B_train']),rows=ar+br,active_phase=False,causal_candidate_comparison=False,independent_seed_replication=False)
def run(a,emit,prior):
    kit=rn.ar.source(a.repo,a.assets);torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=kit;torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(FIXED);np.random.seed(FIXED);torch.manual_seed(FIXED);start=time.monotonic()
    require(rn.ar.available()>=3145728,'bounded actual owner start')
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded actual A192→B96 ordinary stock owner')
    hist=historical_A(HERE/'results_v17e_actual/3719-A288.jsonl.gz')
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=FIXED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    initial=None
    try:
        core.spiking_language_loop.ensure_tokens(list(range(VOCAB)));nr.check_vocab(core,list(range(VOCAB)));panel=build_panel(lambda raw:tokenize_actual(core,raw));require(panel.source_registry_sha==json.loads((HERE/'results_v17/source_registry.json').read_text())['source_registry_sha'],'exact frozen source roster')
        legacy,rows,instances=source_rows(panel);witnesses={s.source_id:expanded_witness(core,s)for s in legacy.values()};asset_sha=H({n:sha((a.assets/'data/gpt2'/n).read_bytes())for n in ('vocab.json','merges.txt')});gate=Gate(core,tuple(legacy.values()),'keyed',emit,capacity=128,key_fn=key,parse_fn=parse)
        def snapshot():return (core.export_runtime_state(),owner_stamp(core,nr,panel,gate,asset_sha),tuple(frozenset(r)for r in gate.rows),torch.get_rng_state().clone(),random.getstate(),np.random.get_state())
        def restore(s):
            core.load_runtime_state(s[0],remove_missing_attributes=True);torch.set_rng_state(s[3]);random.setstate(s[4]);np.random.set_state(s[5]);gate.rows=[set(r)for r in s[2]];z=owner_stamp(core,nr,panel,gate,asset_sha)
            if z!=s[1]:emit(dict(stage='v17f_current_owner_restore_mismatch',expected=asdict(s[1]),actual=asdict(z),different=[k for k in asdict(z)if getattr(z,k)!=getattr(s[1],k)],raw_parity_waived=False))
            require(z==s[1],'exact current native raw owner/W/clock/RNG/CA3/Mesh/source lease restore, no historical cache normalization');return z
        def terminal(status,**kw):
            restore(initial);emit(dict(stage='terminal',status=status,seed=FIXED,exact_original_restore=True,active_phase=False,active_factorial=False,release_permitted=False,wall=time.monotonic()-start,**kw))
        initial=snapshot();A=panel.A;B=panel.Btrain+panel.Bheld
        emit(dict(stage='v17f_start',seed=FIXED,registry=panel.source_registry_sha,owner=asdict(initial[1]),prior=prior,A_schedule=[list(fixed_A_extended(panel,w))for w in range(1,7)],B_schedule=[list(fixed_B(panel,w))for w in (1,2,3)],B_native_waves=[7,8,9],fixed_B96_checkpoint=True,active_phase=False,exposed_seed=True))
        pre=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A-pristine',True,asset_sha);require(not all(z['exact']for z in pre.values()),'genuine prior A not already acquired')
        for w in range(1,7):
            train_A_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,fixed_A_extended(panel,w),w,emit,guard)
            if w not in (3,6):continue
            tag='A'+str(32*w)
            post=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,tag,True,asset_sha);c=compare_checkpoint(post,hist[tag]);emit(dict(stage='v17f_exact_historical_A_checkpoint',tag=tag,exact=sum(z['exact']for z in post.values()),**c))
            if not c['all_exact']:terminal('HISTORICAL_A_NOT_EXACT_NO_B',checkpoint=tag,B_started=False);return
        n=sum(z['exact']for z in post.values());require(n==24,'exact genuine acquired A192')
        Q,X,targets,floor,old_guard=make_guard(core,nr,panel,post,emit);now=owner_stamp(core,nr,panel,gate,asset_sha)
        gb,reads=from_native_A(panel,post,owner_sha=now.raw_owner,basis_sha=receipt(Q)['raw_sha'],margin_reserve_sha=receipt(floor)['raw_sha'],feature_hash=lambda a:nr.data_sha256(torch.from_numpy(a)));gsha=gb.verify(panel);require(np.array_equal(reads,X.numpy()),'actual 16x2 guard reads, static observation only')
        anchor=snapshot();require(anchor[1]==now,'same actual current acquired A owner frozen')
        emit(dict(stage='v17f_A_anchor',owner=asdict(anchor[1]),guard=asdict(gb),guard_sha=gsha,guard_activated=False,static_margin_not_native_score_claim=True))
        # Fixed entire B48 baseline, no B target used in source cue/geometry.
        B_before=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,B,'source_cue',emit,guard,'B-before',True,asset_sha)
        try:restore(anchor)
        except ValueError as e:
            if str(e)!='exact current native raw owner/W/clock/RNG/CA3/Mesh/source lease restore, no historical cache normalization':raise
            terminal('A_CURRENT_RAW_RESTORE_NO_GO',A_acquired=True,B_started=False);return
        for w in (1,2,3):
            # exact ordinary trainer, native continuity after A waves1-6;
            # reuse passive drain without claiming A event names for B.
            def log(z):
                d=dict(z)
                if z['stage']=='v17d_A_passive_cap_chunk':d['stage']='v17f_B_passive_cap_chunk'
                elif z['stage']=='v17d_A_wave_terminal':d['stage']='v17f_B_wave_terminal'
                emit(d)
            train_A_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,fixed_B(panel,w),6+w,log,guard)
        # One fixed terminal A24+B48 same chronological B96 owner.
        end=owner_stamp(core,nr,panel,gate,asset_sha)
        A_after=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A-after-B96',True,asset_sha)
        B_after=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,B,'source_cue',emit,guard,'B96',True,asset_sha)
        require(owner_stamp(core,nr,panel,gate,asset_sha)==end and end.tick==anchor[1].tick+960,'same actual B96 terminal owner and exact evaluation rollback')
        result=score_transition(panel,post,A_after,B_before,B_after);emit(dict(stage='v17f_actual_terminal_AB',owner=asdict(end),**result))
        restore(anchor);terminal('ACTUAL_ORDINARY_A192_B96_COMPLETE',A_acquired=True,B_started=True,A_retained=result['A']['retained'],B_post_exact=result['B']['post_exact'],B_strict_new=result['B']['strict_new'],B_held=result['B_held'],actual_B_training_ticks=960)
    finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--donor',type=Path,required=True);p.add_argument('--verify-only',action='store_true');p.add_argument('--run-mechanism-only',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--seconds',type=int,default=2400);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();a.donor=a.donor.resolve()
    v17b_pins();prior=prerequisite_receipts();pin=json.loads((HERE/'V17F_SOURCE_PINS.json').read_text())
    for k,v in pin.items():require(sha((HERE.parents[2]/k).read_bytes())==v,'exact frozen ordinary AB sources '+k)
    load_donor(a.donor);rn.ar.source(a.repo,a.assets)
    if a.verify_only:
        require(not a.run_mechanism_only and a.out is None,'verification no owner');from salience_fixture_v9 import Fixture
        f=Fixture(a.repo,a.assets/'data/gpt2',seed=FIXED);p0=build_panel(f.tokenize);require(p0.source_registry_sha==json.loads((HERE/'results_v17/source_registry.json').read_text())['source_registry_sha'],'exact source registry')
        print(json.dumps(dict(stage='V17F_STOCK_RETENTION_PREFLIGHT',seed=FIXED,sources=len(p0.sources),pins=len(pin),A192=192,B96=len(sum((fixed_B(p0,w)for w in (1,2,3)),())),B_eval=len(p0.Btrain+p0.Bheld),A_eval=len(p0.A),native_owner_created=False,active_phase=False,active_factorial=False),sort_keys=True));return
    require(a.run_mechanism_only and a.out is not None,'explicit assigned single owner slot ordinary AB retention')
    with a.out.open('xb')as handle,gzip.GzipFile(filename='',mode='wb',fileobj=handle,mtime=0,compresslevel=3)as g:
        n=0
        def emit(z):
            nonlocal n
            r=(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();n+=len(r);require(n<=1024**3,'bounded raw receipts');g.write(r);g.flush()
        try:run(a,emit,prior)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),active_phase=False,active_factorial=False,release_permitted=False,disposable_owner_discarded=True));raise
if __name__=='__main__':main()
