#!/usr/bin/env python3
"""Prospective seed3601 bounded stock-only cache portability diagnostic.
Raw native owner equality NOT normalized or waived; no phase/active credit.
"""
from __future__ import annotations
import argparse,base64,json,random,resource,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;sys.path.insert(0,str(HERE.parents[2]))
for p in (BASE/'next_native',BASE/'blue_hmce_native',HERE):sys.path.insert(0,str(p))
import run_native as rn
import run_diagnostic_v12c as d12c
import run_acquisition_v12b as v12b
from apical_cache_v12d import ObserveCache,dependencies,proof,cache_semantic,invalidate_derived_cache,semantic_call_signature,EXPECTED
from owner_diff_v12c import snapshot_fields,diff_fields
from parity_metadata_v12b import training_parity_fingerprint
from acquisition_v12 import h
from typed_geometry import require,sha,canon
SEED=3601;ARMS=('bare_A','bare_B','passive_original_no_reencode');EOS=50256

def pins():
    p=json.loads((HERE/'V12D_SOURCE_PINS.json').read_text())
    for k,v in p.items():require(sha((BASE/k).read_bytes())==v,'exact frozen source '+k)
    return p
def stamp(core,nr):return dict(owner=nr.digest(core),W=h(core.spiking_language_loop.w_projector),tick=int(core.chemistry.tick),updates=int(core.spiking_language_loop.total_updates))
def capture_cache(core):
    c=getattr(core,'_apical_episode_cache',None)
    require(isinstance(c,dict),'actual historical apical receipt missing; explicit diagnostic refusal')
    k=c.get('key');require(type(k)is tuple and k[0]=='torch.float32'and k[1]==(64,)and type(k[2])is bytes and len(k[2])==256,'actual historical native cache query key')
    q=__import__('torch').from_numpy(np.frombuffer(k[2],dtype='<f4').copy())
    require(np.isfinite(q.numpy()).all(),'actual finite cache query')
    return q,dict(raw_cache_sha=nr_data(c),historical_stamp=c.get('memory_stamp'),semantic=cache_semantic(c),live_dependencies=dependencies(core),live_proof=proof(core,q))
def nr_data(x):
    from ziwago.organism.trainer_handoff import data_sha256
    return data_sha256(x)
def exact_raw_signature(p):return sha(canon({k:p[k]for k in ('actual','ranks','receipts','events')}))
def full_free(core,rnkit,c,observer_emit):
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rnkit;ids=list(range(50257));before=stamp(core,nr);log=[]
    ref=GenerationCase(c['key'],c['key'],c['prompt'],('diagnostic-only',))
    with core.evaluation_context():
        with ObserveCache(core,log.append).scope(),rn.cap.observe_source(core,'stock')as events,observe(core,[],ids,1)as(ranks,receipts):
            gen=core.pure_neural_generate_response(c['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
        end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before['tick'],end_tick=end,max_tokens=2,recovery=1,release=True)
        actual=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before['tick'],max_tokens=2,expected_vocab_count=50257);actual.update(check)
    require(stamp(core,nr)==before,'exact actual free read owner/W/tick rollback')
    require(log,'actual native apical cache observer called during free read')
    p=dict(source=c['key'],actual=actual,ranks=ranks,receipts=receipts,events=events,cache_calls=log,
           cache_semantic_call_sha=semantic_call_signature(log),owner_before=before,owner_after=stamp(core,nr))
    p['raw_native_signature']=exact_raw_signature(p);observer_emit(p);return p
def cache_leaf_classification(diff):
    # This is NOT a normalization for raw parity. Classify only the exact
    # non-time leaves observed at the six known native tuple positions:
    # (name, id(value), data_ptr, shape, dtype, _version).
    rows=[]
    for z in diff['non_timestamp_differences']:
        p=z['path'];valid=False
        if len(p)==7 and p[:4]==['core','_apical_episode_cache','memory_stamp','items']and type(p[4])is int and 0<=p[4]<len(EXPECTED)and p[5]=='items'and p[6]in (1,2,5):
            a,b=z['a'],z['b'];valid=a is not None and b is not None and a['kind']==b['kind']=='int'
            label=('python_identity'if p[6]==1 else'tensor_data_ptr'if p[6]==2 else'tensor_version')
            rows.append(dict(path=p,dependency=EXPECTED[p[4]],slot=label,classified_historical_admission_metadata=valid,a=None if a is None else a.get('value'),b=None if b is None else b.get('value')))
        else:rows.append(dict(path=p,classified_historical_admission_metadata=False))
    return dict(rows=rows,only_reviewed_apical_stamp_slots=all(r['classified_historical_admission_metadata']for r in rows),count=len(rows),raw_parity_waived=False)
def direct_probe(core,q,restore,post,nr,cold,emit):
    restore();before=stamp(core,nr);require(before==post,'exact historical post-training snapshot before probe')
    old=proof(core,q)
    require(not old['hit_expected'],'restored historical cache must not authenticate itself')
    clear=None
    if cold:
        clear=invalidate_derived_cache(core)
        invalidated=stamp(core,nr)
        require(invalidated['W']==post['W']and invalidated['tick']==post['tick']and invalidated['updates']==post['updates'] and invalidated['owner']!=post['owner'],'explicit derived cache cold raw owner difference, zero physical/writer changes')
    log=[]
    with ObserveCache(core,log.append).scope():
        first=core._language_apical_context(q);second=core._language_apical_context(q)
    require(len(log)==2 and [r['actual_resolve_calls']for r in log]==[1,0]and log[0]['returned_semantic_sha']==log[1]['returned_semantic_sha'],'actual first recompute and exact subsequent native hit')
    require(first==second and stamp(core,nr)['W']==post['W']and stamp(core,nr)['tick']==post['tick'],'direct cache lookup no actual weight or tick changes')
    z=dict(mode='explicit_cold'if cold else'historical_restored',historical_before=old,explicit_invalidation=clear,actual_calls=log,
           semantic_call_sha=semantic_call_signature(log),recomputed_payload=log[0]['returned_payload'],
           historical_payload_changed_on_recompute=old['cache_payload']!=log[0]['returned_payload'],raw_owner_after_probes=stamp(core,nr))
    restore();require(stamp(core,nr)==post,'exact raw historical snapshot rollback after exclusive cache diagnostic')
    emit(z);return z
def run(a,emit):
    pinfiles=pins();kit=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch,Flat,Pair,GenerationCase,score_raw,nr,observe=kit
    by,rows,direct=v12b.source_inventory()
    if a.verify_only:
        from salience_fixture_v9 import Fixture
        f=Fixture(a.repo.resolve(),a.assets.resolve()/'data/gpt2',seed=SEED)
        v12b.freeze(lambda p:f.tokenize(p.encode())[0],lambda ids:b''.join(bytes(f.tok._GPT2_BYTE_DECODER[c]for c in f.rev[i])for i in ids).decode(),rows+direct)
        print('V12D_SOURCE_ASSET_RUNTIME_PASS',len(rows),len(direct),'native_owner_created',False);return
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    start=time.monotonic();require(rn.ar.available()>=3145728,'bounded owner start')
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded cache diagnostic owner')
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        v12b.freeze(core.encode_text,lambda ids:core.decode_tokens(list(ids)),rows+direct)
        tr=[r for r in rows if r['split']=='train'];groups=sorted({tuple(r['group'])for r in tr});buckets=[[r for r in tr if tuple(r['group'])==g]for g in groups]
        require(len(groups)==4 and all(len(g)==12 for g in buckets),'same exact V12b/c source probe');probe=[g[0]for g in buckets]
        initial=core.export_runtime_state();pin=stamp(core,nr)
        def restore(s,st):
            core.load_runtime_state(s,remove_missing_attributes=True);require(stamp(core,nr)==st,'exact complete raw owner/W/tick/update rollback')
        emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,pins=pinfiles,arms=ARMS,owner=pin,probe=probe,
                  scope='stock-only cache portability diagnostic, no phase witness, no raw-owner normalization, no experimental writer'))
        basefields=None;basepos=None;basecache=None;basetrain=None;basepanel=None;baseprobe=None;outcome={}
        for arm in ARMS:
            guard();restore(initial,pin);local=[];cachecalls=[]
            def log(z):local.append(z);emit(dict(z,arm=arm))
            with ObserveCache(core,cachecalls.append).scope():
                t,wr=d12c.train_arm(core,Pair,probe,by,arm,log,guard)
            train_sem=semantic_call_signature(cachecalls);require(cachecalls,'actual training cache path observed')
            credit=[z for z in local if z['stage']=='native_pair_credit']
            post=stamp(core,nr);post_snapshot=core.export_runtime_state();guard();require(nr.data_sha256(post_snapshot)==post['owner'],'actual complete post-training owner snapshot')
            snap=core.export_runtime_state(reuse_tensors=True,versions={});meta=training_parity_fingerprint(snap,[z['pair_id']for z in credit],nr.data_sha256);fields=snapshot_fields(snap,nr.data_sha256);guard()
            require(meta['raw_owner']==fields['raw_owner']==post['owner'],'exact historical raw state fingerprint')
            pos=dict(**meta,W=post['W'],ticks=t['physical_ticks'],native=t['native'],pair_credit=[z['actual']for z in credit])
            q,cache=capture_cache(core)
            field_index=d12c.fields_file(a.fields,arm,fields)
            if basefields is None:
                basefields=fields;basepos=pos;basecache=cache;basetrain=train_sem;rawdiff=None;cls=dict(rows=[],only_reviewed_apical_stamp_slots=True,count=0,raw_parity_waived=False)
            else:
                rawdiff=diff_fields(basefields,fields,[z['path']for z in basepos['timestamps']]);cls=cache_leaf_classification(rawdiff)
            noncache_exact=basepos['W']==pos['W']and basepos['ticks']==pos['ticks']and basepos['native']==pos['native']and basepos['pair_credit']==pos['pair_credit']and basepos['raw_rng']==pos['raw_rng']and basepos['raw_organism_rng']==pos['raw_organism_rng']and basepos['normalized_provenance']==pos['normalized_provenance']and cls['only_reviewed_apical_stamp_slots']
            old_cache_payload_exact=cache['semantic']==basecache['semantic'];dep_exact=cache['live_dependencies']['dependencies']==basecache['live_dependencies']['dependencies']and cache['live_dependencies']['threshold']==basecache['live_dependencies']['threshold']
            training_cache_semantic_exact=train_sem==basetrain
            emit(dict(stage='post_training_raw_diagnostic',arm=arm,owner=post,raw_training_parity=pos,raw_field_diff=rawdiff,classified=cls,fields=field_index,
                      raw_strict_parity=basepos['normalized_owner']==pos['normalized_owner'],noncache_non_timestamp_exact=noncache_exact,
                      historical_cache=cache,historical_payload_exact=old_cache_payload_exact,current_dependency_content_exact=dep_exact,
                      training_cache_calls=cachecalls,training_cache_semantic_exact=training_cache_semantic_exact))
            if arm!='bare_A':del fields
            del snap
            rest=lambda:restore(post_snapshot,post)
            p0=direct_probe(core,q,rest,post,nr,False,lambda z:emit(dict(stage='direct_cache_probe',arm=arm,**z)))
            p1=direct_probe(core,q,rest,post,nr,True,lambda z:emit(dict(stage='direct_cache_probe',arm=arm,**z)))
            direct_exact=p0['semantic_call_sha']==p1['semantic_call_sha']and p0['recomputed_payload']==p1['recomputed_payload']
            if baseprobe is None:baseprobe=(p0['semantic_call_sha'],p1['semantic_call_sha'])
            direct_across_arms=(p0['semantic_call_sha'],p1['semantic_call_sha'])==baseprobe
            panels={}
            for c in probe:
                guard();rest();ph=full_free(core,kit,c,lambda p:emit(dict(stage='panel',arm=arm,mode='historical_restored',panel=p)))
                rest();cold=invalidate_derived_cache(core);cold_stamp=stamp(core,nr)
                require(cold_stamp['W']==post['W']and cold_stamp['tick']==post['tick']and cold_stamp['updates']==post['updates']and cold_stamp['owner']!=post['owner'],'explicit derived cold read changes raw cache only, no training or clocks')
                pc=full_free(core,kit,c,lambda p:emit(dict(stage='panel',arm=arm,mode='explicit_cold',invalidation=cold,panel=p)))
                rest()
                panels[c['key']]=dict(historical=ph['raw_native_signature'],cold=pc['raw_native_signature'],historical_cache=ph['cache_semantic_call_sha'],cold_cache=pc['cache_semantic_call_sha'],
                    same_actual_physical_full_vocab=ph['raw_native_signature']==pc['raw_native_signature'],same_cache_semantics=ph['cache_semantic_call_sha']==pc['cache_semantic_call_sha'])
            if basepanel is None:basepanel=panels
            actual_across_arms=panels==basepanel
            result=dict(noncache_non_timestamp_exact=noncache_exact,historical_payload_exact=old_cache_payload_exact,current_dependency_content_exact=dep_exact,training_cache_semantic_exact=training_cache_semantic_exact,
                        same_recompute_hit_and_payload_direct=direct_exact,direct_across_arms=direct_across_arms,actual_full_vocab_physical_pairs_exact=all(p['same_actual_physical_full_vocab']for p in panels.values()),
                        actual_cache_semantics_pairs_exact=all(p['same_cache_semantics']for p in panels.values()),actual_across_arms_exact=actual_across_arms,
                        raw_strict_parity=basepos['normalized_owner']==pos['normalized_owner'],raw_owner=post['owner'],normalized_owner=pos['normalized_owner'],cache_leaf_count=cls['count'],panels=panels)
            outcome[arm]=result;emit(dict(stage='arm_terminal',arm=arm,outcome=result,raw_post_owner_preserved=stamp(core,nr)==post))
            restore(initial,pin);del post_snapshot
        gates=('noncache_non_timestamp_exact','historical_payload_exact','current_dependency_content_exact','training_cache_semantic_exact','same_recompute_hit_and_payload_direct',
               'direct_across_arms','actual_full_vocab_physical_pairs_exact','actual_cache_semantics_pairs_exact','actual_across_arms_exact')
        ok=all(all(x[g]for g in gates)for x in outcome.values())
        emit(dict(stage='terminal',status='SCOPED_CACHE_PORTABILITY_DIAGNOSTIC_PASS'if ok else'SCOPED_CACHE_PORTABILITY_DIAGNOSTIC_FAIL',
            raw_strict_parity_waived=False,prior_V12b_V12c_raw_fail_preserved=True,diagnostic_portability_only=ok,phase_witness_started=False,active_credit=False,
            gates=gates,outcomes=outcome,actual_owner_restored=stamp(core,nr)==pin,wall=time.monotonic()-start,release_permitted=False))
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',type=Path);p.add_argument('--fields',type=Path);p.add_argument('--seconds',type=int,default=1200);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    if a.verify_only:require(a.out is None and a.fields is None,'verify-only no owner');run(a,print)
    else:
        require(a.out is not None and a.fields is not None,'full diagnostic receipt and fields required');a.fields.mkdir(parents=True,exist_ok=False)
        with a.out.open('x')as file:
            def emit(r):file.write(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');file.flush()
            try:run(a,emit)
            except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),phase_witness_started=False,active_credit=False,release_permitted=False));raise
