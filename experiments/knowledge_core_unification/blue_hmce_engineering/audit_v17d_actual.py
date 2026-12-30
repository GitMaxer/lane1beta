#!/usr/bin/env python3
"""Read-only streaming audit of actual V17d. No native owner/actuator."""
import argparse,base64,collections,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
def need(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def audit(path):
    hashraw=hashlib.sha256();nbytes=0;stages=collections.Counter();panels=collections.defaultdict(list);waves={};caps=collections.defaultdict(lambda:dict(chunks=0,physical=0,events=0,ticks=[]));start=None;terminal=None;A_gate=None;guard=None;B_ref=None;B_repeat=None;writer_counts=collections.Counter();unknown=[];strict_diffs=[];scored_arrays=0
    with gzip.open(path,'rb')as f:
        for l in f:
            hashraw.update(l);nbytes+=len(l);r=json.loads(l);st=r['stage'];stages[st]+=1
            if st=='v17d_start':start=r;need(r['seed']==3719 and not r['active_phase'] and len(r['A_schedule'])==3 and all(len(w)==32 and len(set(w))==16 and all(w.count(s)==2 for s in set(w))for w in r['A_schedule']),'fixed 3x32 two each source A96 schedule')
            elif st=='v17d_A_passive_cap_chunk':
                q=caps[r['wave']];need(q['chunks']==r['chunk'] and len(r['events'])<=512,'bounded exact passive capture chunks');q['chunks']+=1;q['events']+=len(r['events']);p=[z for z in r['events']if z['stage']=='physical'];q['physical']+=len(p);q['ticks'].extend(z['tick']for z in p)
            elif st=='v17_native_source_writer':writer_counts[int(r['lesson'].split('-')[0][4:])]+=1
            elif st=='v17d_A_wave_terminal':
                w=r['wave'];t=r['training'];need(w not in waves and w in (1,2,3) and t['expected_positions']==64 and t['physical_ticks']==320 and len(t['lessons'])==32 and t['scored']+t['eventless']==64 and r['source_native_writes']==32,'actual complete A wave')
                q=caps[w];need(q['physical']==320 and q['chunks']==r['chunks'] and q['ticks']==list(range(t['start_tick']+1,t['end_tick']+1)),'actual native chronological physical frames all captured despite chunk drain')
                waves[w]=dict(ticks=t['physical_ticks'],scored=t['scored'],eventless=t['eventless'],actual_source_writers=r['source_native_writes'],cap_chunks=q['chunks'],cap_events=q['events'],start=t['start_tick'],end=t['end_tick'])
            elif st=='v17_actual_free':
                p=r['actual'];ids=[];check=True;first_ranking=None
                for rank in r['ranks']:
                    if not rank['eventful']:check=False;continue
                    b=base64.b64decode(rank['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');need(a.size==50257 and np.isfinite(a).all() and sha(b)==rank['score_f32_sha256'] and int(a.argmax())==rank['winner'],'independent full-vocab native score byte and argmax');ids.append(rank['winner']);scored_arrays+=1
                    if rank['position']==0:
                        target=r['expected'][0];v=a[target];other=a.copy();other[target]=-np.inf;first_ranking=dict(target_rank=int(np.sum(a>v))+1,target_margin=float(v-other.max()),target_eos_margin=float(v-a[50256]),winner=rank['winner'])
                if check:need(ids==p['decision_ids'],'actual free decision IDs match native score winners')
                exact=check and ids==r['expected'] and p['learned_eos'] and p['eventless_decisions']==0
                need(not r['exact']or exact,'exact result never claims unavailable or incorrect content+EOS')
                selected=[x for x in r['source_receipts']if x['stage']=='v17_source_selected'];need(len(selected)==1 and not selected[0]['foreign_fallback'] and not r['target_output_authority']and not r['teacher_forced'],'actual source scope without foreign row authority or teacher at eval')
                panels[r['tag']].append(dict(source=r['source_instance_sha'],source_id=r['source_id'],category=r['category'],first_ranking=first_ranking,expected=r['expected'],decisions=p['decision_ids'],eventful=check,exact=r['exact'],ticks=p['physical_ticks'],immediate_eos=p['immediate_eos'],row=selected[0]['selected_row'],rowless=selected[0]['rowless_known_geometry'],owner=r['owner']['raw_owner'],W=r['owner']['W']))
            elif st=='v17d_A_gate':A_gate=r
            elif st=='v17d_A_position_guard':guard=r
            elif st=='v17d_P18_reference':B_ref=r
            elif st=='v17d_stock_repeat':B_repeat=r
            elif st=='v17d_unknown_actual_wrapped_prepare':unknown.append(r);need(r['owner_before']==r['owner_after'] and r['actual_prepare_calls']==1 and r['actual_cleanup_calls']==0 and not r['foreign_cue'],'actual scoped unknown pipeline refusal')
            elif st=='v17d_raw_current_owner_restore_mismatch':strict_diffs.append(r)
            elif st=='terminal':terminal=r
    need(start is not None and terminal is not None and not terminal.get('active_phase',False) and not terminal.get('active_factorial',False) and not terminal.get('release_permitted',False),'actual terminal, no active candidate')
    for tag,rows in panels.items():
        need(len({x['source']for x in rows})==len(rows) and len({(x['owner'],x['W'])for x in rows})==1,'one fixed native owner per separately restored panel')
    if A_gate is not None:
        before=panels['A-pristine'];after=panels['A96'];need(len(before)==len(after)==24 and [x['source']for x in before]==[x['source']for x in after] and set(waves)=={1,2,3} and sum(w['ticks']for w in waves.values())==960 and all(writer_counts[w]==32 for w in waves),'actual complete A96 and both 24 equal source panels')
        n=sum(x['exact']for x in after);need(A_gate['exact']==n and A_gate['acquired']==(n==24),'actual strict acquisition gate parity')
        if n<24:need(not terminal.get('B_started',False) and B_ref is None and B_repeat is None and guard is None and not any(w==10 for w in writer_counts),'strict failed A means no actual B or phase writer')
    if guard is not None:need(len(guard['guard']['rows'])==32 and len({(r['source_instance_sha'],r['position'],r['prefix_sha'])for r in guard['guard']['rows']})==32 and not guard['guard_activated'],'position-aware actual old A guard not active')
    if B_ref is not None:need(A_gate and A_gate['acquired'] and len(B_ref['reference']['slots'])==8 and B_ref['reference']['anchor']==B_ref['reference']['restored'] and not B_ref['activation'],'immutable same owner ordinary actual B reference')
    if B_repeat is not None:need(B_ref is not None and B_repeat['reference_sha']==B_ref['reference_sha'] and not B_repeat['actual_W_path_matched_to_virtual_claim']and not B_repeat['actual_phase_writer'] and len(B_repeat['virtual'])==8 and all(not v['proposal_applied']for v in B_repeat['virtual']),'actual B stock and virtual dose no activation')
    sums={k:dict(n=len(v),exact=sum(r['exact']for r in v),eventful=sum(r['eventful']for r in v),immediate_eos=sum(r['immediate_eos']for r in v),physical_ticks=sum(r['ticks']for r in v),rows=v)for k,v in panels.items()}
    return dict(raw_sha=hashraw.hexdigest(),raw_bytes=nbytes,gzip_sha=sha(path.read_bytes()),stages=dict(stages),verified_full_score_arrays=scored_arrays,waves=waves,panels=sums,A_gate=A_gate,actual_unknown_pipeline=len(unknown),guard=guard is not None,B_reference=B_ref is not None,B_repeat=B_repeat,raw_current_restore_differences=strict_diffs,terminal=terminal,scope='Actual raw streaming audit; terminal owner restore assertion and writer receipts, no independent full owner matrix snapshot replay.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=audit(a.raw);a.out.write_text(json.dumps(z,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in z.items()if k not in ('panels','B_repeat')},sort_keys=True));print(json.dumps({k:{a:b for a,b in v.items()if a!='rows'}for k,v in z['panels'].items()},sort_keys=True))
