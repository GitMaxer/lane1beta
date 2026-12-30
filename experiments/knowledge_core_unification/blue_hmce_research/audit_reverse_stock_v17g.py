#!/usr/bin/env python3
"""Independent actual V17g B192→A96 full panel/source/ordinary writer audit.
No native owner; only actual raw receipt replay and independent frozen source table.
"""
import argparse,base64,collections,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
from audit_r18_actual_chronology_trajectory import typed_sha
D=Path(__file__).parent;ENG=D.parent/'blue_hmce_engineering';VOCAB=50257;EOS=50256
VOCAB_SHA='fb4797e1d0df6c4abe57194b37b89d779c1e13427a43a9679786dd7da403a47d'
GROUPS=('A_train','A_grammar','B_train','B_pair','B_grammar','B_both')
def need(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def arr(z,kind='sha256'):
    b=base64.b64decode(z['b64'],validate=True);need(sha(b)==z[kind],'exact actual typed tensor payload');a=np.frombuffer(b,dtype=np.dtype(z['dtype'])).reshape(z['shape']);need(np.isfinite(a).all(),'finite actual typed tensor payload');return a

def selected(r):
    q=[e for e in r['source_receipts']if e['stage']=='v17_source_selected'];need(len(q)==1 and q[0]['source_instance_sha']==r['source_instance_sha']and not q[0]['foreign_fallback']and q[0]['source_only']and not q[0]['output_authority']and q[0]['protected_delivery'],'actual literal source-selected cue, no foreign/target authority');return q[0]

def check_cue(z):
    # Native scope hashes the cue body before renaming its stage for emission.
    b={k:v for k,v in z.items()if k!='cue_sha'};b['stage']='v17_source_cue';need(sha(canon(b))==z['cue_sha'],'actual source cue exact body digest');need(arr(z['base'],'raw_sha').shape==arr(z['delivered'],'raw_sha').shape==arr(z['postcleanup'],'raw_sha').shape==(64,)and z['actual_precleanup_sha']==z['delivered']['raw_sha']and z['actual_postcleanup_sha']==z['postcleanup']['raw_sha'],'actual native source transport/postcleanup q receipt')

def source_begin(r,source):
    need(r['source_instance_sha']==source['source_sha']and r['source_id']==source['source_id']and r['source_sha']==source['raw_sha'] and r['raw_bpe_ids']==source['ids'] and r['bpe_piece_shas']==[sha(base64.b64decode(x,validate=True))for x in source['pieces']] and r['source_only'],'exact current source literal/actual BPE witness')

def panel_read(r,source,target,keep_reads=False):
    need(r['source_id']==source['source_id'] and r['source_instance_sha']==source['source_sha'] and r['raw_sha']==source['raw_sha'] and r['category']==source['category']and r['expected']==target['tokens'] and not r['teacher_forced']and not r['target_output_authority']and r['literal_source_scope_authority'],'exact independent frozen source/expected scoring table without teacher eval')
    q=selected(r);check_cue(q);beg=[x for x in r['source_receipts']if x['stage']=='v17_source_begin'];need(len(beg)==1,'one actual source prep');source_begin(beg[0],source);need(beg[0]['lesson']==q['lesson'],'actual source cue joins actual prep')
    # Source mode records literal protected actual stimulus and SDR occurrence.
    stim=[x for x in r['source_receipts']if x['stage']=='v17_native_stimulus'];sdr=[x for x in r['source_receipts']if x['stage']=='v17_native_sdr'];need(len(stim)==len(sdr)==q['actual_cleanup_attempts'] and len(stim)>0 and all(a['actual_ids']==b['actual_ids']==[source['ids'][i]for i in a['actual_sites']] and a['actual_sites']==b['actual_sites'] for a,b in zip(stim,sdr)),'actual protected occurrence stimulus/SDR join')
    a=r['actual'];ranks=r['ranks'];recs=r['receipts'];need(len(ranks)==len(recs)==a['decision_count']==len(a['raw_decisions']) and 1<=len(ranks)<=2,'complete actual native decision receipts');need(a['decision_ids']==[x['selected']for x in a['raw_decisions']if x['selected']is not None]and a['eventless_decisions']==sum(not x['eventful']for x in a['raw_decisions']),'actual free native selected/eventless receipts');phys=[x for x in r['events']if x['stage']=='physical'];need(len(phys)==a['physical_ticks']and [x['tick']for x in phys]==list(range(r['owner']['tick']+1,r['owner']['tick']+1+len(phys))),'actual chronological read-only cap physical ticks from common owner')
    bytick={x['tick']:x for x in phys};score_n=0;en=0;reads=[];read_hashes=[];win=[];first=None
    for rank,rec,d0 in zip(ranks,recs,a['raw_decisions']):
        b=base64.b64decode(rank['score_f32_b64'],validate=True);s=np.frombuffer(b,dtype='<f4');need(s.size==VOCAB and np.isfinite(s).all()and sha(b)==rank['score_f32_sha256'] and rank['full_vocabulary_count']==rec['vocabulary']==VOCAB and rec['vocabulary_sha256']==VOCAB_SHA and rank['target']is None and rank.get('target_eos_margin')is None,'actual full ordered native score arrays, no target passed to native observer');score_n+=1;need(rank['position']==rec['position']==d0['position'] and rank['prefix']==rec['prefix'] and rank['eventful']==rec['eventful']==d0['eventful'] and int(s.argmax())==rec['argmax']==d0['argmax'],'actual native argmax and event status');need(all(t in bytick and bytick[t]['position']==rank['position']for t in rec['physical_frame_ticks']),'actual committed decision physical tick join')
        if not rank['eventful']:continue
        en+=1;need(int(s.argmax())==rank['winner'],'actual independent free full vocabulary winner');win.append(rank['winner'])
        if rank['position']==0:first=rank['winner']
        if keep_reads:
            h=[e for e in r['events']if e['stage']=='decoder_component'and e['pos']==rank['position']and e['prefix']==rank['prefix']and typed_sha(e['read'])==rank['feature_sha256']];need(h,'actual committed read feature typed hash');x=h[-1];reads.append(arr(x['read']).copy());read_hashes.append(sha(canon(dict(rank=rank,event=x,source=r['source_instance_sha']))))
    need(win==a['decision_ids'],'actual eventful free ids from full score arrays');exact=bool(en==len(ranks)and win==target['tokens']and a['learned_eos']and a['eventless_decisions']==0 and a['observed_output'].strip()==target['text']);need(r['exact']==exact,'exact genuine content+natural EOS, no unavailable success')
    return dict(source=r['source_instance_sha'],category=r['category'],expected=r['expected'],first=first,decisions=a['decision_ids'],eventful_first=first is not None,exact=exact,natural_eos=a['learned_eos'],row=q['selected_row'],learned_row=r['learned_row_authority'],owner=r['owner'],physical_ticks=a['physical_ticks'],score_arrays=score_n,eventful_scores=en,guard_reads=reads,guard_read_hashes=read_hashes)

def distinct_wave():return dict(chunks=0,cap={},source_begin={},selected={},token={},writes={},writer={},credit={},training=None)
def lesson_key(r):return int(r['lesson'].split('-')[0][4:]),r['lesson']
def inspect_training(z,waves,source_map,target_map,expected_by_wave):
    st=z['stage']
    if st in ('v17g_B_passive_cap_chunk','v17g_A_passive_cap_chunk','v17d_A_passive_cap_chunk'):
        q=waves[z['wave']];need(q['chunks']==z['chunk']and len(z['events'])<=512,'exact bounded passive cap chunks');q['chunks']+=1
        for x in z['events']:
            if x['stage']=='physical':
                need(x['tick']not in q['cap'],'unique actual physical teacher cap frame');q['cap'][x['tick']]=(sha(arr(x['mesh']).tobytes()),sha(arr(x['spikes']).tobytes()))
    elif st in ('v17_source_begin','v17_source_selected','v17_native_source_writer','v17_token_physical'):
        wave,lesson=lesson_key(z);q=waves[wave];idx=int(lesson.split('-')[1]);need(0<=idx<32 and wave in expected_by_wave,'actual frozen lesson ordinal');k=expected_by_wave[wave][idx];source=source_map[k];target=target_map[k];need(lesson==f'wave{wave}-{idx}-{source["source_id"]}'and z['source_instance_sha']==k and z['source_sha']==source['raw_sha'],'exact frozen ordinary source teacher schedule')
        if st=='v17_source_begin':source_begin(z,source);need(lesson not in q['source_begin'],'one actual literal preparation per ordinary lesson');q['source_begin'][lesson]=z['source_instance_sha']
        elif st=='v17_source_selected':check_cue(z);need(lesson in q['source_begin'] and lesson not in q['selected'] and z['protected_delivery']and z['source_only']and not z['foreign_fallback']and not z['output_authority'],'one actual qualified source cue selected');q['selected'][lesson]=z['cue_sha']
        elif st=='v17_token_physical':
            pos=z['position'];need(pos in (0,1)and (lesson,pos)not in q['token'] and z['prefix']==target['tokens'][:pos] and z['cue_sha']==q['selected'][lesson] and len(z['ticks'])==len(z['frames'])==4 and z['ticks']==[x['tick']for x in z['frames']] and sha(canon(z['frames']))==z['physical_sha'],'actual source/prefix/native teacher four physical frames');t=[]
            for f in z['frames']:
                t.append((f['tick'],sha(arr(f['mesh_activity'],'raw_sha').tobytes()),sha(arr(f['spikes'],'raw_sha').tobytes())))
            q['token'][lesson,pos]=dict(eventful=z['eventful'],frames=t)
        else:
            need(lesson in q['selected'] and lesson not in q['writes']and z['cue_sha']==q['selected'][lesson]and z['source_only']and not z['output_authority'] and z['actual_native_writer_delivered']==[source['ids'][i]for i in z['actual_delivered_sites']] and all(i in source['ids']for i in z['actual_native_writer_raw_input']),'actual ordinary source-only writer retained occurrence/cue join');arr(z['actual_query'],'raw_sha');q['writes'][lesson]=z['row']
    elif st=='writer':
        w=z['wave'];lesson=z['lesson_id'];q=waves[w];r=z['receipt'];pos=r['position'];need((lesson,pos)in q['token'] and (lesson,pos)not in q['writer'] and r['lesson_id']==lesson and type(r['scored'])is bool and type(r['w_applied'])in (int,float)and math.isfinite(r['w_applied'])and r['w_applied']>=0,'actual ordinary native writer position/dose');idx=int(lesson.split('-')[1]);target=target_map[expected_by_wave[w][idx]];need(r['teacher_target']==target['tokens'][pos] and (r['scored'] or r['w_applied']==0.),'ordinary teacher target exact, eventless no W write');q['writer'][lesson,pos]=dict(scored=r['scored'],loss_status=r['loss_status'],dose=r['w_applied'])
    elif st=='native_pair_credit':
        w=z['wave'];lesson=z['lesson_id'];q=waves[w];idx=int(lesson.split('-')[1]);target=target_map[expected_by_wave[w][idx]];need(lesson not in q['credit'] and z['mode']=='bare_stock'and len(z['actual'])==2,'actual native ordinary pair credit not active phase');
        for pos,x in enumerate(z['actual']):
            wr=q['writer'][lesson,pos];need(x['pair_id']==z['pair_id'] and x['target_position']==pos and x['target_token_id']==target['tokens'][pos]and x['prefix_ids']==target['tokens'][:pos]and x['loss_status']==wr['loss_status'] and bool(x['mesh_event_available'])==wr['scored'],'actual native teacher pair/position/target/event credit exact')
        q['credit'][lesson]=True
    elif st=='training':
        q=waves[z['wave']];need(q['training']is None and z['mode']=='bare_stock' and z['cloned_writer_sha']=='none','actual ordinary native train, no active writer clone');q['training']=z

def verify_wave(z,waves,source_map,expected_by_wave):
    w=z['wave'];q=waves[w];t=z['training'];ls=[source_map[k]['source_id']for k in expected_by_wave[w]];lessons=[f'wave{w}-{i}-{k}'for i,k in enumerate(ls)];need(q['training']==t and t['lessons']==ls and t['expected_positions']==64 and t['physical_ticks']==320 and t['start_tick']==320*(w-1)and t['end_tick']==320*w and t['scored']+t['eventless']==64 and z['source_native_writes']==32 and not z['actual_phase_writer'] and z['chunks']==q['chunks'] and list(q['cap'])==list(range(t['start_tick']+1,t['end_tick']+1)),'complete actual chronological ordinary teacher wave/physical cap count')
    need(list(q['source_begin'])==lessons and list(q['selected'])==lessons and list(q['writes'])==lessons and list(q['credit'])==lessons and list(q['token'])==list(q['writer'])==[(l,i)for l in lessons for i in (0,1)],'exact teacher source/row/token/writer/credit wave schedule');need(all(q['cap'][tick]==(mh,sp)for x in q['token'].values()for tick,mh,sp in x['frames']),'actual token physical frames byte-joined to passive cap');need(sum(x['scored']for x in q['writer'].values())==t['scored'],'actual eventful ordinary writer count');return dict(ticks=320,source_writers=32,writer_receipts=64,scored=t['scored'],eventless=t['eventless'],actual_W_dose_sum=sum(x['dose']for x in q['writer'].values()),row_count=len(set(q['writes'].values())),actual_token_cap_joins=256)

def pair(k,x,y):
    need(x['source']==y['source']==k and x['expected']==y['expected']and x['category']==y['category'],'same old/new exact source instance');a,b=x['exact'],y['exact'];f0,f1=x['eventful_first'],y['eventful_first'];t=x['expected'][0];return dict(source=k,category=x['category'],exact_pre=a,exact_post=b,retained=a and b,old_lost=a and not b,strict_new=f0 and x['first']!=t and not a and b,unavailable_to_exact=not f0 and b,onset_correct_to_exact=f0 and x['first']==t and not a and b,eventful_first_pre=f0,eventful_first_post=f1,first_correct_pre=f0 and x['first']==t,first_correct_post=f1 and y['first']==t,natural_eos_pre=x['natural_eos'],natural_eos_post=y['natural_eos'],decision_pre=x['decisions'],decision_post=y['decisions'])
def totals(rr):
    return dict(n=len(rr),pre_exact=sum(z['exact_pre']for z in rr),post_exact=sum(z['exact_post']for z in rr),retained=sum(z['retained']for z in rr),old_lost=sum(z['old_lost']for z in rr),strict_new=sum(z['strict_new']for z in rr),unavailable_to_exact=sum(z['unavailable_to_exact']for z in rr),onset_correct_to_exact=sum(z['onset_correct_to_exact']for z in rr),pre_eventful=sum(z['eventful_first_pre']for z in rr),post_eventful=sum(z['eventful_first_post']for z in rr),pre_first_correct=sum(z['first_correct_pre']for z in rr),post_first_correct=sum(z['first_correct_post']for z in rr),pre_eos=sum(z['natural_eos_pre']for z in rr),post_eos=sum(z['natural_eos_post']for z in rr))

def B_stats(B,pre,post):
    need(set(pre)==set(post)==set(B)and len(B)==48,'whole same B48 checkpoint');rr=[pair(k,pre[k],post[k])for k in B];return dict(B=totals(rr),B_held=totals([z for z in rr if z['category']!='B_train']),strata={g:totals([z for z in rr if z['category']==g])for g in GROUPS[2:]},rows=rr,strict_current_B48=all(z['exact_post']for z in rr)and not all(z['exact_pre']for z in rr),no_schedule_adaptation=True)
def BA_stats(B,A,old,new,pre,post):
    need(set(old)==set(new)==set(B)and set(pre)==set(post)==set(A) and all(z['exact']for z in old.values()),'no conditional pool; strict actual whole B48 prior and all A24');br=[pair(k,old[k],new[k])for k in B];ar=[pair(k,pre[k],post[k])for k in A];return dict(B=totals(br),A=totals(ar),old_B_retention_exact=sum(z['retained']for z in br),B_held=totals([z for z in br if z['category']!='B_train']),A_held=totals([z for z in ar if z['category']!='A_train']),strata={g:totals([z for z in br+ar if z['category']==g])for g in GROUPS},rows=br+ar,active_phase=False,active_factorial=False,causal_candidate_comparison=False,independent_seed_replication=False)

def audit(raw):
    reg=json.loads((ENG/'results_v17/source_registry.json').read_text());off=json.loads((D/'V17G_OFFLINE_PREFLIGHT.json').read_text());source_map={r['source_sha']:r for r in reg['sources']};target_map=off['teacher_scoring_only'];need(off['registry']==reg['source_registry_sha'] and len(source_map)==76 and len(target_map)==72,'frozen actual source roster and independent ordinary teacher table');B=reg['groups']['B_train']+reg['groups']['B_pair']+reg['groups']['B_grammar']+reg['groups']['B_both'];A=reg['groups']['A_train']+reg['groups']['A_grammar'];expected={i+1:v for i,v in enumerate(off['B_schedule']+off['A_schedule'])};h=hashlib.sha256();nbytes=0;counts=collections.Counter();waves=collections.defaultdict(distinct_wave);wv={};panels=collections.defaultdict(dict);checkpoints={};guard=anchor=result=start=t=None;anchor_restore=None;score_n=0;errors=[]
    with gzip.open(raw,'rb')as f:
        for l in f:
            h.update(l);nbytes+=len(l);z=json.loads(l);st=z['stage'];counts[st]+=1
            if st=='v17g_start':
                start=z;need(z['seed']==3719 and z['registry']==off['registry'] and z['B_schedule']==off['B_schedule'] and z['A_schedule']==off['A_schedule'] and z['B_native_waves']==list(range(1,7))and z['A_native_waves']==[7,8,9]and z['B_eval']==B and z['A_eval']==A and not z['conditional_prior_pool']and not z['active_phase']and z['owner']['tick']==0,'fixed exposed reverse native schedule and clean prior gate')
            elif st=='v17_actual_free':
                tag=z['tag'];k=z['source_instance_sha'];need(k not in panels[tag] and k in target_map,'unique exact source full-read');r=panel_read(z,source_map[k],target_map[k],keep_reads=tag=='B192'and source_map[k]['category']=='B_train');panels[tag][k]=r;score_n+=r['score_arrays']
            elif st in ('v17g_B_wave_terminal','v17g_A_wave_terminal'):
                w=z['wave'];need(w not in wv and (st=='v17g_B_wave_terminal')==(w<=6),'exact B then A phase wave schedule');wv[w]=verify_wave(z,waves,source_map,expected)
            elif st=='v17g_B_checkpoint':checkpoints[z['tag']]=z
            elif st=='v17g_B_passive_guard':guard=z
            elif st=='v17g_B_anchor':anchor=z
            elif st=='v17g_B_anchor_restored':anchor_restore=z
            elif st=='v17g_actual_terminal_BA':result=z
            elif st=='v17g_current_owner_restore_mismatch':errors.append(z)
            elif st=='terminal':t=z
            else:inspect_training(z,waves,source_map,target_map,expected)
    need(start and t and not t.get('active_phase',False) and not t.get('active_factorial',False) and not t.get('release_permitted',False),'actual terminal no active candidate');
    for tag,group in panels.items():need(len({canon(r['owner'])for r in group.values()})==1,'one exact full current restored owner per panel')
    metrics={}
    for tag,z in checkpoints.items():
        q=B_stats(B,panels['B-pristine'],panels[tag]);need(all(z[k]==v for k,v in q.items())and z['owner']==next(iter(panels[tag].values()))['owner']and z['lessons']==(96 if tag=='B96'else 192),'actual full B checkpoint/strict acquisition independently recomputed');metrics[tag]=q
    if guard:
        Btrain=reg['groups']['B_train'];rs=[panels['B192'][k]for k in Btrain];need(all(x['exact']and x['learned_row']and x['row']is not None and len(x['guard_reads'])==2 for x in rs),'actual Btrain16x2 committed source read/row guard');X=np.stack([q for x in rs for q in x['guard_reads']]);need(np.array_equal(X,arr(guard['X'],'raw_sha')) and guard['source_instances']==[k for k in Btrain for _ in range(2)] and guard['positions']==[0,1]*16 and guard['actual_train_read_receipts']==[q for x in rs for q in x['guard_read_hashes']] and guard['target_columns_train_only']==[t for k in Btrain for t in target_map[k]['tokens']] and not guard['heldout_fit']and not guard['guard_activated'],'exact passive old B train-only physical read and ordinary target-column receipt');Q=arr(guard['basis'],'raw_sha');floor=arr(guard['margin_reserve'],'raw_sha');need(floor.shape==(32,VOCAB)and np.min(floor)>=0 and Q.shape==(X.shape[1],guard['rank']) and np.max(np.abs(Q.T@Q-np.eye(guard['rank'])))<=1e-8 and np.linalg.norm(X-X@Q@Q.T)<=1e-5*max(1.,np.linalg.norm(X)),'passive reserve geometry and train-only span (live W static margin not independently rederived)');body={k:v for k,v in guard.items()if k not in ('stage','guard_sha','guard_activated','static_margin_not_native_score_claim')};need(sha(canon(body))==guard['guard_sha'],'exact passive guard digest')
    stats=None
    if result:
        need(set(wv)==set(range(1,10)) and metrics['B192']['strict_current_B48'] and guard and anchor and anchor_restore and anchor['guard_sha']==guard['guard_sha'] and anchor['strict_B48']and anchor_restore['owner']==anchor['owner']and anchor_restore['exact'],'strict actually acquired prior gate before all nine ordinary waves');need(next(iter(panels['B192'].values()))['owner']==next(iter(panels['A-before'].values()))['owner']==anchor['owner']and next(iter(panels['B-after-A96'].values()))['owner']==next(iter(panels['A96'].values()))['owner']==result['owner'] and result['owner']['tick']==anchor['owner']['tick']+960,'same actual B192 prior and A96 terminal full owner')
        stats=BA_stats(B,A,panels['B192'],panels['B-after-A96'],panels['A-before'],panels['A96']);need(all(result[k]==v for k,v in stats.items()),'actual B48 retention/A24 acquisition independently recomputed all instances');need(t['status']=='ACTUAL_ORDINARY_B192_A96_COMPLETE' and t['B_retained']==stats['B']['retained'] and t['A_post_exact']==stats['A']['post_exact'] and t['A_strict_new']==stats['A']['strict_new'] and t['A_started'] and t['exact_original_restore'] and t['restored_owner']==start['owner'],'actual complete terminal exact original restore and metric receipt')
    if t['status']=='B192_NOT_STRICT_B48_NO_A':need(not t['A_started']and set(wv)==set(range(1,7))and not metrics['B192']['strict_current_B48']and 'A-before'not in panels and result is None and t['restored_owner']==start['owner'],'actual strict prior abstention; no A learning')
    if t['status'] in ('B48_ACQUIRED_PASSIVE_GUARD_NOT_QUALIFIED_NO_A','B_CURRENT_RAW_RESTORE_NO_GO'):need(not t['A_started']and set(wv)==set(range(1,7))and metrics['B192']['strict_current_B48']and result is None,'actual B48 prior, separate guard/restore refusal no A')
    if t['status']=='B_PRISTINE_ALREADY_EXACT_NO_ACQUISITION_NO_A':need(not wv and len(panels['B-pristine'])==48 and all(x['exact']for x in panels['B-pristine'].values())and not t['A_started'],'proper no fresh acquisition gate')
    summary={tag:dict(n=len(p),exact=sum(z['exact']for z in p.values()),eventful_first=sum(z['eventful_first']for z in p.values()),natural_eos=sum(z['natural_eos']for z in p.values()),physical_ticks=sum(z['physical_ticks']for z in p.values()))for tag,p in panels.items()};return dict(raw_sha=h.hexdigest(),raw_bytes=nbytes,gzip_sha=sha(raw.read_bytes()),stages=dict(counts),actual_full_score_arrays=score_n,waves=wv,panels=summary,B_checkpoints=metrics,actual_BA=stats,restore_differences=errors,terminal=t,scope='Exposed seed ordinary B-first→A, strict B48 gate; no active phase/W, no independent seed or matched candidate comparison. Actual passive W margin live receipt separate from independent score and source-physical proof.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=audit(a.raw);a.out.write_text(json.dumps(z,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v if k!='actual_BA'or v is None else {a:b for a,b in v.items()if a!='rows'} for k,v in z.items()},sort_keys=True))
