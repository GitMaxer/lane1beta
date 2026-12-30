#!/usr/bin/env python3
"""Exposed3719 ordinary A96→192→288 fixed schedule. No active phase/W treatment."""
from run_acquired_stock_v17d import *

ACTUAL_A96_GZIP='51e462b419fe131a69a6286a996df90d927a3323e1dc513bb4bc292b15a464bb'
def fixed_A_extended(panel,w):
    require(type(w)is int and 1<=w<=9,'fixed nine exposure waves, no adaptive order')
    A=panel.groups['A_train'];k=tuple(A[(i+3*w+5*j)%16]for j in range(2)for i in range(16))
    require(len(k)==32 and all(k.count(s)==2 for s in A),'exact 2x16 per wave')
    return k
def join_historical_A96(post,path):
    require(sha(path.read_bytes())==ACTUAL_A96_GZIP,'exact preserved exposed V17d raw A96 history')
    h={}
    with gzip.open(path,'rt')as f:
        for l in f:
            z=json.loads(l)
            if z.get('stage')=='v17_actual_free'and z.get('tag')=='A96':h[z['source_instance_sha']]=z
    require(len(h)==len(post)==24 and set(h)==set(post),'exact historical all24 source panel')
    rows=[]
    for k,p in post.items():
        q=h[k]
        pick=lambda z:dict(actual=z['actual'],scores=[(r['eventful'],r.get('score_f32_sha256'))for r in z['ranks']],selected=[(r['selected_row'],r['actual_postcleanup_sha'],r['actual_precleanup_sha'])for r in z['source_receipts']if r['stage']=='v17_source_selected'],W=z['owner']['W'],exact=z['exact'])
        x=pick(p);y=pick(q)
        # actual raw record includes source-case labels, ticks, distribution;
        # compare native decision/content/EOS and actual score SHA, excluding
        # only raw receipt metadata not asserted portable.
        fields=('decision_ids','learned_eos','eventless_decisions','observed_output','physical_ticks')
        x['actual']={f:x['actual'][f]for f in fields};y['actual']={f:y['actual'][f]for f in fields}
        diff=[f for f in x if x[f]!=y[f]];rows.append(dict(source=k,different=diff,exact=not diff))
    return dict(all_exact=all(r['exact']for r in rows),rows=rows,comparison_scope='scores/actual decisions and ticks/current W/physical source rows; historical raw owner not portable',historical_raw_owner_equivalence_claim=False)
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
        initial=snapshot();A=panel.A;emit(dict(stage='v17e_start',seed=FIXED,registry=panel.source_registry_sha,owner=asdict(initial[1]),prior=prior,A_schedule=[list(fixed_A_extended(panel,w))for w in range(1,10)],checkpoints=[96,192,288],exposed_seed=True,active_phase=False))
        pre=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A-pristine',True,asset_sha)
        if all(z['exact']for z in pre.values()):terminal('A_NOT_QUALIFIED_ALREADY_EXACT',A_acquired=False,B_started=False);return
        for w in range(1,10):
            train_A_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,fixed_A_extended(panel,w),w,emit,guard)
            if w not in (3,6,9):continue
            lessons=32*w
            post=panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A'+str(lessons),True,asset_sha);n=sum(z['exact']for z in post.values())
            emit(dict(stage='v17e_A_checkpoint',lessons=lessons,exact=n,n=len(A),acquired=n==len(A),old_exact_sources=[k for k,z in post.items()if z['exact']],same_current_owner=True,training_schedule_adapted=False))
            if w==3:
                # Exposed seed reproduction must match actual historical A96
                # output/score/row/W before extending. Across-process historical
                # whole raw owner digest not assumed portable.
                comparison=join_historical_A96(post,HERE/'results_v17d_actual/3719-A96.jsonl.gz')
                emit(dict(stage='v17e_A96_historical_reproduction',**comparison))
                if not comparison['all_exact']:
                    terminal('EXPOSED_A96_REPRODUCTION_NOT_EXACT_NO_EXTENSION',A_acquired=False,A_exact=n,B_started=False,lessons=96);return
            if n==len(A):break
        if n!=len(A):terminal('A288_NOT_QUALIFIED_NO_B',A_acquired=False,A_exact=n,B_started=False,lessons=lessons);return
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
    v17b_pins();prior=prerequisite_receipts();pin=json.loads((HERE/'V17E_SOURCE_PINS.json').read_text())
    for k,v in pin.items():require(sha((HERE.parents[2]/k).read_bytes())==v,'exact frozen additive source '+k)
    load_donor(a.donor);rn.ar.source(a.repo,a.assets)
    if a.verify_only:
        require(not a.run_mechanism_only and a.out is None,'verification no native owner');from salience_fixture_v9 import Fixture
        f=Fixture(a.repo,a.assets/'data/gpt2',seed=FIXED);panel=build_panel(f.tokenize);require(panel.source_registry_sha==json.loads((HERE/'results_v17/source_registry.json').read_text())['source_registry_sha'],'exact source registry')
        print(json.dumps(dict(stage='V17E_EXTENDED_SAFE_PREFLIGHT',seed=FIXED,sources=len(panel.sources),pins=len(pin),A288=len(sum((fixed_A_extended(panel,w)for w in range(1,10)),())),checkpoints=[96,192,288],exposed_seed=True,native_owner_created=False,active_phase=False,active_factorial=False),sort_keys=True));return
    require(a.run_mechanism_only and a.out is not None,'explicit assigned exposed mechanism-only owner slot, fixed seed3719')
    with a.out.open('xb')as handle,gzip.GzipFile(filename='',mode='wb',fileobj=handle,mtime=0,compresslevel=3)as g:
        count=0
        def emit(z):
            nonlocal count
            b=(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();count+=len(b);require(count<=1024**3,'bounded raw receipts');g.write(b);g.flush()
        try:run(a,emit,prior)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),active_phase=False,active_factorial=False,release_permitted=False,disposable_owner_discarded=True));raise
if __name__=='__main__':main()
