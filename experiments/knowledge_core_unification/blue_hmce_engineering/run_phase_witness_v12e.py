#!/usr/bin/env python3
"""V12e prospective actual same-owner teacher/free phase witness, no active credit.
Requires independent terminal P12 audit of V12d and fresh narrowed portability gate.
Raw strict V12b/c failure preserved; every probe restores exact original raw state.
"""
from __future__ import annotations
import argparse,base64,json,random,resource,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;sys.path.insert(0,str(HERE.parents[2]))
for p in (BASE/'next_native',BASE/'blue_hmce_native',HERE):sys.path.insert(0,str(p))
import run_native as rn
import run_cache_portability_v12d as d12d
import run_diagnostic_v12c as d12c
import run_acquisition_v12b as v12b
from apical_cache_v12d import ObserveCache,dependencies,proof,cache_semantic,invalidate_derived_cache,semantic_call_signature
from owner_diff_v12c import snapshot_fields,diff_fields
from parity_metadata_v12b import training_parity_fingerprint
from acquisition_v12 import h
from typed_geometry import require,sha,canon
SEED=3601;ARMS=('bare_A','passive_original_no_reencode');EOS=50256
RAW_V12D_SHA='aa6aed6a3fcfc32cd867ecaea0c406cc5f8b4492de5f7194ffb1a1134de404dc'
RAW_V12C_SHA='09e96e73fde9f79432cd9d3e2b044fd48f00906354070b4f0e135cc213fc8f58'
P12_SHA='9e18adeed5d91d2f0091e544af75190421b2ddedce2f0402ef097a8a3406995d'
GATES=('noncache_non_timestamp_exact','historical_payload_exact','current_dependency_content_exact','training_cache_semantic_exact','same_recompute_hit_and_payload_direct','direct_across_arms','actual_full_vocab_physical_pairs_exact','actual_cache_semantics_pairs_exact','actual_across_arms_exact')

def pins():
    p=json.loads((HERE/'V12E_SOURCE_PINS.json').read_text())
    for k,v in p.items():require(sha((BASE/k).read_bytes())==v,'exact frozen source '+k)
    return p

def p12_gate(raw_path,audit_path,audit_sha):
    """Independent P12 result is mandatory, exact hash supplied by root after verification.
    Machine guard checks full completed audit, prior raw failure and exact original raw run.
    No mere native runner self-report can open this phase witness.
    """
    require(raw_path is not None and audit_path is not None and type(audit_sha)is str and len(audit_sha)==64,'independent P12 terminal audit required')
    b=raw_path.read_bytes();require(sha(b)==RAW_V12D_SHA,'exact actual V12d raw receipt')
    train=json.loads(b.splitlines()[-1]);a=audit_path.read_bytes();require(sha(a)==audit_sha==P12_SHA,'explicit exact pinned independent P12 result SHA')
    r=json.loads(a);term=r['terminal'];require(term==train and term['status']=='SCOPED_CACHE_PORTABILITY_DIAGNOSTIC_PASS'and term['diagnostic_portability_only']is True and term['actual_owner_restored']is True,'complete independent actual cache portability result')
    require(r['prefix']['sha256']==RAW_V12D_SHA and r['prefix']['initial_size']==r['prefix']['complete_bytes']==len(b) and r['prefix']['trailing_partial_bytes']==0 and r['prefix']['complete_lines']==len(b.splitlines()) and r['source_pin_sha']==sha((HERE/'V12D_SOURCE_PINS.json').read_bytes())and tuple(term['gates'])==GATES and term['raw_strict_parity_waived']is False and term['prior_V12b_V12c_raw_fail_preserved']is True and term['phase_witness_started']is False and term['active_credit']is False and term['release_permitted']is False,'prior raw strict failure not waived, exact source pins')
    require(set(r['arms'])==set(term['outcomes'])=={'bare_A','bare_B','passive_original_no_reencode'}and all(r['arms'][k]['result']==v and all(v[g]is True for g in GATES)for k,v in term['outcomes'].items()),'independent complete actual arm gates')
    require(not term['outcomes']['bare_B']['raw_strict_parity'] and not term['outcomes']['passive_original_no_reencode']['raw_strict_parity'],'preserved raw strict retry FAIL')
    prior=r.get('prior_v12c');require(isinstance(prior,dict)and prior['prefix']['sha256']==RAW_V12C_SHA and prior['prior_status']=='FAIL_STRICT_PARITY'and prior['same_initial_owner_and_probe']is True and prior['actual_passive_writer_receipts_compared']==prior['actual_entire_writer_receipts_equal']==8,'independent P12 links prior V12c strict refusal')
    return dict(p12_audit_sha=audit_sha,v12d_raw_sha=RAW_V12D_SHA,scope='independent scoped derived cache portability only; not raw parity nor writer activation',initial_owner=r['initial_owner'],gates=list(GATES),prior_v12c_sha=RAW_V12C_SHA,raw_strict_parity_waived=False)

def cold_diff_only(a,b):
    d=diff_fields(a,b,[]);rows=d['non_timestamp_differences'];prefix=['core','_apical_episode_cache']
    require(a['raw_owner']!=b['raw_owner']and rows and all(z['path'][:2]==prefix for z in rows),'only exact reviewed derived cache subtree differs on cold invalidation')
    require(not d['reviewed_timestamp_differences'],'no timestamp exception in cold same-owner state')
    return d

def first_free(nr,p):
    ranks=p['ranks'];require(ranks and ranks[0]['position']==0 and ranks[0]['prefix']==[],'actual ordinary first empty prefix rank')
    if not ranks[0]['eventful']:return None
    import torch
    out=[]
    for e in p['events']:
        if e['stage']!='decoder_component'or e['pos']!=0 or e['prefix']!=[]:continue
        b=base64.b64decode(e['read']['b64'],validate=True);a=np.frombuffer(b,dtype='<f4').copy()
        require(e['read']['sha256']==sha(b),'actual cap decoder read bytes')
        if nr.data_sha256(torch.from_numpy(a))==ranks[0]['feature_sha256']:
            out.append(dict(read_sha=sha(b),read_b64=e['read']['b64'],tick=e['tick'],receipt_sha=sha(canon({'event':e,'rank':ranks[0],'receipt':p['receipts'][0],'source':p['source']}))))
    require(out,'actual first committed read cap/native rank join')
    return out[-1]

def teacher(core,Pair,x,by,wave,emit,guard):
    """Ordinary original unmodified native teacher; exact pre-W read/error/score.
    Actual full lesson executes once, then caller restores raw anchor.
    """
    local=[];cache=[];loop=core.spiking_language_loop;old_writer=loop._learn_token.__func__
    def log(z):local.append(z);emit(z)
    from passive_acquisition_v12c import PassiveScope,source_scope_no_reencode
    scope=PassiveScope(loop,{f'wave{wave}-0-{x["key"]}':by[x['key']]})
    with ObserveCache(core,cache.append).scope(),rn.cap.observe_source(core,'stock')as events,source_scope_no_reencode(core,scope,[x],by,log,rn.ar.hook):
        t=rn.ar.train(core,Pair,[x],wave,scope,log,guard);wr=scope.rows
    require(loop._learn_token.__func__ is old_writer and '_learn_token'not in vars(loop),'actual original native teacher writer not patched')
    require(len(wr)==2 and len(cache)>0 and wr[0]['position']==0 and wr[0]['source_sha']==x['raw_sha']and all(z['candidate_status']=='passive_unmodified_native_writer'for z in wr),'actual full ordinary teacher and source join')
    t0=wr[0];cap=[e for e in events if e['stage']=='decoder_component'and e['pos']==0 and e['prefix']==[]]
    verified=bool(t0['scored']and any(e['read']['sha256']==t0['teacher_read_sha']for e in cap))
    if t0['scored']:require(verified,'actual teacher cap decoder read equals original pre-write native prediction read')
    require(all(z['w_before']==z['w_after']if not z['scored']else z['delta_certificate']is not None and z['delta_certificate']['expected_after']==z['w_after']for z in wr),'actual ordinary native rounded writer receipts')
    return dict(training=t,writer=wr,teacher_events=events,cache_calls=cache,cache_semantic_call_sha=semantic_call_signature(cache),teacher_before_write_cap_verified=verified,
        ordinary_records=[z for z in local if z['stage'] in ('native_pair_credit','v12c_actual_prepare')],training_updates_discarded=True)

def physical_compare(t,f):
    t0=t['writer'][0];r=f['receipts'][0];tp=[e for e in t['teacher_events']if e['stage']=='physical'and e['tick']<=t0['ticks'][-1]]
    fp=[e for e in f['events']if e['stage']=='physical'and e['tick']<=r['tick_after']]
    tc=[e for e in t['teacher_events']if e['stage']=='selected_query'];fc=[e for e in f['events']if e['stage']=='selected_query']
    require(len(tc)==len(fc)==1,'actual same-source selected query receipt')
    out=[]
    for a,b in zip(tp,fp):
        def cos(k):
            x=np.frombuffer(base64.b64decode(a[k]['b64'],validate=True),dtype='<f4');y=np.frombuffer(base64.b64decode(b[k]['b64'],validate=True),dtype='<f4')
            return float(x@ y/max(1e-12,float(np.linalg.norm(x)*np.linalg.norm(y))))if x.shape==y.shape else None
        out.append(dict(teacher_tick=a['tick'],free_tick=b['tick'],teacher_position=a['position'],free_position=b['position'],teacher_prep=a['prep'],free_prep=b['prep'],
            input_exact=a['input']['sha256']==b['input']['sha256'],mesh_exact=a['mesh']['sha256']==b['mesh']['sha256'],router_exact=a['router']['sha256']==b['router']['sha256'],weights_exact=a['weights']['sha256']==b['weights']['sha256'],active_exact=a['active']==b['active'],mesh_cos=cos('mesh'),input_cos=cos('input')))
    return dict(query_exact=tc[0]['q']['sha256']==fc[0]['q']['sha256'],poles_exact=tc[0]['poles']==fc[0]['poles'],teacher_frames=tp,free_frames=fp,ordinal=out)

def phase_join(nr,x,t,f,W):
    z=t['writer'][0];require(z['w_before']==W and z['source_sha']==x['raw_sha']and z['position']==0 and z['actual_phase']['onset'],'actual teacher starts exact common W and native onset')
    q=first_free(nr,f);ph=physical_compare(t,f)
    if not(z['scored']and q is not None):return dict(source=x['key'],source_sha=x['raw_sha'],qualified=False,reason='missing_actual_eventful_teacher_or_free_read',teacher_eventful=z['scored'],free_eventful=q is not None,**ph)
    require(t['teacher_before_write_cap_verified'],'actual teacher pre-W cap join')
    tr=base64.b64decode(z['teacher_read_b64'],validate=True);fr=base64.b64decode(q['read_b64'],validate=True)
    ts=base64.b64decode(z['scores_b64'],validate=True);fs=base64.b64decode(f['ranks'][0]['score_f32_b64'],validate=True)
    require(sha(tr)==z['teacher_read_sha'] and sha(fr)==q['read_sha']and sha(ts)==z['scores_sha']and sha(fs)==f['ranks'][0]['score_f32_sha256'],'exact actual native teacher/free read and full-vocab score bytes')
    a,b=np.frombuffer(tr,dtype='<f4'),np.frombuffer(fr,dtype='<f4');as0,bs0=np.frombuffer(ts,dtype='<f4'),np.frombuffer(fs,dtype='<f4')
    require(a.shape==b.shape==(516,)and as0.shape==bs0.shape==(50257,)and z['teacher_target']==x['response_ids'][0],'actual full-vocab ordinary teacher target audit only')
    target=z['target_col'];mask=np.arange(50257)!=target
    return dict(source=x['key'],source_sha=x['raw_sha'],qualified=True,teacher_read_sha=sha(tr),free_read_sha=sha(fr),teacher_score_sha=sha(ts),free_score_sha=sha(fs),teacher_receipt=z['receipt_sha'],free_receipt=q['receipt_sha'],
        read_cos=float(a@b/max(1e-12,float(np.linalg.norm(a)*np.linalg.norm(b)))),teacher_target_margin=float(as0[target]-as0[mask].max()),free_target_margin=float(bs0[target]-bs0[mask].max()),teacher_score_audit_only=True,actual_same_initial_W=W,**ph)

def run(a,emit):
    p=pins();kit=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch,Flat,Pair,GenerationCase,score_raw,nr,observe=kit;by,rows,direct=v12b.source_inventory()
    all_args=(a.v12d_raw,a.p12_receipt,a.p12_sha)
    if a.verify_only:
        from salience_fixture_v9 import Fixture
        f=Fixture(a.repo.resolve(),a.assets.resolve()/'data/gpt2',seed=SEED);v12b.freeze(lambda x:f.tokenize(x.encode())[0],lambda ids:b''.join(bytes(f.tok._GPT2_BYTE_DECODER[c]for c in f.rev[i])for i in ids).decode(),rows+direct)
        status=None if not any(all_args)else p12_gate(*all_args)
        print('V12E_SOURCE_ASSET_RUNTIME_PASS',len(rows),len(direct),'native_owner_created',False,'independent_P12_gate',bool(status));return
    external=p12_gate(*all_args) # before owner creation, no permissive flag
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
    require(rn.ar.available()>=3145728,'bounded fresh owner start')
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded V12e diagnostic owner')
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);v12b.freeze(core.encode_text,lambda ids:core.decode_tokens(list(ids)),rows+direct)
        tr=[r for r in rows if r['split']=='train'];groups=sorted({tuple(r['group'])for r in tr});buckets=[[r for r in tr if tuple(r['group'])==g]for g in groups];require(len(groups)==4 and all(len(g)==12 for g in buckets),'same exact V12d source probe');probe=[g[0]for g in buckets]
        def snap():return (core.export_runtime_state(),d12d.stamp(core,nr),torch.get_rng_state().clone(),random.getstate(),np.random.get_state())
        def restore(s):
            core.load_runtime_state(s[0],remove_missing_attributes=True);torch.set_rng_state(s[2]);random.setstate(s[3]);np.random.set_state(s[4]);require(d12d.stamp(core,nr)==s[1],'exact original raw owner/W/tick/update rollback')
        initial=snap();require(initial[1]==external['initial_owner'],'same exact pristine V12d/P12 initial owner')
        emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,pins=p,prior_independent=external,owner=initial[1],probe=probe,scope='actual same-owner phase diagnostic only, no active credit, raw strict prior FAIL preserved'))
        base=None;anchor=None;anchor_fields=None;anchor_cache=None;anchor_direct=None;qualification={}
        # Two same-start stock arms repeat live portability on the current owner.
        for arm in ARMS:
            guard();restore(initial);local=[];cache=[]
            def log(z):local.append(z);emit(dict(z,arm=arm))
            with ObserveCache(core,cache.append).scope():t,wr=d12c.train_arm(core,Pair,probe,by,arm,log,guard)
            cr=[z for z in local if z['stage']=='native_pair_credit'];post=snap();s=core.export_runtime_state(reuse_tensors=True,versions={});fields=snapshot_fields(s,nr.data_sha256);m=training_parity_fingerprint(s,[z['pair_id']for z in cr],nr.data_sha256);del s
            require(fields['raw_owner']==m['raw_owner']==post[1]['owner'],'actual full raw post owner fingerprint');q,hist=d12d.capture_cache(core);train_sem=semantic_call_signature(cache)
            pos=dict(**m,W=post[1]['W'],ticks=t['physical_ticks'],native=t['native'],pair_credit=[z['actual']for z in cr]);ix=d12c.fields_file(a.fields,arm,fields)
            if base is None:base=(pos,fields,hist,train_sem);diff=None;cls=dict(rows=[],only_reviewed_apical_stamp_slots=True,count=0,raw_parity_waived=False)
            else:diff=diff_fields(base[1],fields,[z['path']for z in base[0]['timestamps']]);cls=d12d.cache_leaf_classification(diff)
            eq=all(pos[k]==base[0][k]for k in ('W','ticks','native','pair_credit','raw_rng','raw_organism_rng','normalized_provenance'))and cls['only_reviewed_apical_stamp_slots']
            gates=dict(noncache_non_timestamp_exact=eq,historical_payload_exact=hist['semantic']==base[2]['semantic'],current_dependency_content_exact=hist['live_dependencies']['dependencies']==base[2]['live_dependencies']['dependencies']and hist['live_dependencies']['threshold']==base[2]['live_dependencies']['threshold'],training_cache_semantic_exact=train_sem==base[3])
            emit(dict(stage='current_portability_state',arm=arm,raw_strict_parity=pos['normalized_owner']==base[0]['normalized_owner'],raw_training_parity=pos,raw_field_diff=diff,classified=cls,fields=ix,historical_cache=hist,training_cache_calls=cache,gates=gates))
            rest=lambda:restore(post);p0=d12d.direct_probe(core,q,rest,post[1],nr,False,lambda z:emit(dict(stage='current_direct_cache',arm=arm,**z)));p1=d12d.direct_probe(core,q,rest,post[1],nr,True,lambda z:emit(dict(stage='current_direct_cache',arm=arm,**z)))
            direct=(p0['semantic_call_sha'],p1['semantic_call_sha'],p0['recomputed_payload'],p1['recomputed_payload']);gates.update(actual_direct_miss_hit_exact=direct[0]==direct[1]and direct[2]==direct[3],direct_across_arms=anchor_direct is None or direct==anchor_direct)
            require(all(gates.values()),'fresh scoped derived cache portability gate before phase');qualification[arm]=gates
            if anchor_direct is None:anchor_direct=direct
            if arm=='passive_original_no_reencode':anchor=post;anchor_fields=fields;anchor_cache=hist
            else:del post
        del base
        require(anchor is not None and all(all(x.values())for x in qualification.values()),'fresh current scoped phase anchor qualified')
        restore(anchor);cold=invalidate_derived_cache(core);cold_stamp=d12d.stamp(core,nr);cold_fields=snapshot_fields(core.export_runtime_state(reuse_tensors=True,versions={}),nr.data_sha256);d=cold_diff_only(anchor_fields,cold_fields);del cold_fields,anchor_fields
        require(cold_stamp['W']==anchor[1]['W']and cold_stamp['tick']==anchor[1]['tick']and cold_stamp['updates']==anchor[1]['updates'],'cold exact W/tick/update')
        require(dependencies(core)['dependencies']==anchor_cache['live_dependencies']['dependencies'],'cold all six live dependency content exact')
        emit(dict(stage='anchor_cold_exact_noncache',original_raw=anchor[1],explicit_cold_raw=cold_stamp,field_diff=d,invalidation=cold,raw_parity_waived=False));restore(anchor)
        emit(dict(stage='phase_gate',qualification=qualification,prior_independent=True,raw_strict_parity_waived=False,phase_witness_started=True,active_credit=False,anchor=anchor[1]))
        allpairs=[]
        for i,x in enumerate(probe):
            pair={}
            for mode in ('historical_restored','explicit_cold'):
                def prepare():
                    restore(anchor)
                    if mode=='explicit_cold':invalidate_derived_cache(core);require(d12d.stamp(core,nr)==cold_stamp,'exact scoped cold starting state')
                    else:require(d12d.stamp(core,nr)==anchor[1],'exact historical starting raw state')
                    return d12d.stamp(core,nr)
                guard();fs=prepare();f=d12d.full_free(core,kit,x,lambda z:emit(dict(stage='free_phase',mode=mode,source=x['key'],panel=z)));require(d12d.stamp(core,nr)==fs,'exact actual free read starting raw state restored')
                ts=prepare();require(ts==fs,'same actual raw owner start teacher vs free');t=teacher(core,Pair,x,by,10+i,lambda z:emit(dict(z,phase_cache_mode=mode,source=x['key'])),guard)
                require(t['writer'][0]['w_before']==ts['W'],'actual first native teacher prior W equals same common owner');post=d12d.stamp(core,nr)
                join=phase_join(nr,x,t,f,ts['W']);restore(anchor)
                require(d12d.stamp(core,nr)==anchor[1],'exact original historical raw rollback after teacher/free pair')
                teacher_sig=sha(canon(dict(writer=t['writer'],events=t['teacher_events'],cache=t['cache_semantic_call_sha'],ordinary=t['ordinary_records'],training=t['training'])))
                z=dict(mode=mode,source=x['key'],starting_raw=ts,original_historical_anchor=anchor[1],actual_teacher_post_before_discard=post,raw_historical_rollback_exact=True,teacher_original_writer=True,training_updates_discarded=True,teacher=t,free_signature=f['raw_native_signature'],teacher_signature=teacher_sig,join=join,train_and_free_policy_identical=False,teacher_recovery=0,free_recovery=1,teacher_full_window=True,free_release=True)
                pair[mode]=z;emit(dict(stage='phase_pair',**z))
            a0,b0=(pair[k]for k in ('historical_restored','explicit_cold'))
            eq=dict(free_exact=a0['free_signature']==b0['free_signature'],teacher_exact=a0['teacher_signature']==b0['teacher_signature'],phase_join_exact=a0['join']==b0['join'])
            # Distinct raw historical owner vs explicit cold; equivalence only this tested cache path.
            require(all(eq.values()),'same-source teacher/free physical score and cache semantics differ across explicit cold')
            allpairs.append(dict(source=x['key'],scoped_cache_pair_exact=eq,eventful_phase_join=a0['join']['qualified'],query_exact=a0['join']['query_exact'],poles_exact=a0['join']['poles_exact'],read_cos=a0['join'].get('read_cos')))
            emit(dict(stage='source_terminal',outcome=allpairs[-1]))
        restore(anchor);restore(initial)
        emit(dict(stage='terminal',status='SCOPED_SAME_OWNER_PHASE_WITNESS_COMPLETE',actual_owner_restored=d12d.stamp(core,nr)==initial[1],phase_witness_started=True,phase_pairs=allpairs,independent_eventful_joins=sum(x['eventful_phase_join']for x in allpairs),raw_strict_parity_waived=False,prior_V12b_V12c_raw_fail_preserved=True,active_credit=False,release_permitted=False,wall=time.monotonic()-start))
    finally:core.close()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',required=True,type=Path);ap.add_argument('--assets',required=True,type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--fields',type=Path);ap.add_argument('--v12d-raw',type=Path);ap.add_argument('--p12-receipt',type=Path);ap.add_argument('--p12-sha');ap.add_argument('--seconds',type=int,default=1800);ap.add_argument('--verify-only',action='store_true');a=ap.parse_args()
    if a.verify_only:require(a.out is None and a.fields is None,'verify-only no owner');run(a,print)
    else:
        require(a.out is not None and a.fields is not None,'full raw phase receipts and actual typed fields required');a.fields.mkdir(parents=True,exist_ok=False)
        with a.out.open('x')as file:
            def emit(r):file.write(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');file.flush()
            try:run(a,emit)
            except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),active_credit=False,raw_strict_parity_waived=False,release_permitted=False));raise
