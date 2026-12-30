#!/usr/bin/env python3
"""Independent actual V17f ordinary A192→B96 full-panel audit, no owner."""
import argparse,base64,collections,gzip,hashlib,json
from pathlib import Path
import numpy as np
def need(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def history(path):
    need(sha(path.read_bytes())=='c5b23898135fe1bb196bc84e69289bbee35ca3530c863a2bb8127f01b7acc8a6','exact prior V17e raw gzip')
    out={}
    with gzip.open(path,'rt')as f:
        for l in f:
            z=json.loads(l)
            if z.get('stage')=='v17_actual_free'and z.get('tag')in ('A96','A192'):out[(z['tag'],z['source_instance_sha'])]=witness(z)
    need(len(out)==48,'exact prior A96/A192 source baseline');return out
def witness(z):
    p=z['actual'];return dict(actual={k:p[k]for k in ('decision_ids','learned_eos','eventless_decisions','observed_output','physical_ticks')},full_scores=[(r['eventful'],r.get('score_f32_sha256'))for r in z['ranks']],physical_pin=[(r['tick'],r['input']['sha256'],r['mesh']['sha256'],r['spikes']['sha256'])for r in z['events']if r['stage']=='physical'],selected=[(r['selected_row'],r['actual_postcleanup_sha'],r['actual_precleanup_sha'])for r in z['source_receipts']if r['stage']=='v17_source_selected'],W=z['owner']['W'],exact=z['exact'])
def audit(path,prior):
    rawsha=hashlib.sha256();rawbytes=0;counts=collections.Counter();caps=collections.defaultdict(lambda:dict(chunks=0,ticks=[],events=0));waves={};panels=collections.defaultdict(dict);history_checks={};history_emitted={};writers=collections.Counter();score_arrays=0;start=None;terminal=None;result=None;anchor=None;diffs=[]
    with gzip.open(path,'rb')as f:
        for l in f:
            rawsha.update(l);rawbytes+=len(l);z=json.loads(l);st=z['stage'];counts[st]+=1
            if st=='v17f_start':
                start=z;need(z['seed']==3719 and not z['active_phase'] and len(z['A_schedule'])==6 and len(z['B_schedule'])==3 and z['B_native_waves']==[7,8,9]and all(len(w)==32 and len(set(w))==16 and all(w.count(s)==2 for s in set(w))for w in z['A_schedule']+z['B_schedule']),'predeclared symmetric ordinary A192/B96 exactly')
            elif st in ('v17d_A_passive_cap_chunk','v17f_B_passive_cap_chunk'):
                q=caps[z['wave']];need(q['chunks']==z['chunk'] and len(z['events'])<=512,'exact bounded passive cap chunks');q['chunks']+=1;q['events']+=len(z['events']);q['ticks'].extend(e['tick']for e in z['events']if e['stage']=='physical')
            elif st=='v17_native_source_writer':writers[int(z['lesson'].split('-')[0][4:])]+=1
            elif st in ('v17d_A_wave_terminal','v17f_B_wave_terminal'):
                w=z['wave'];t=z['training'];q=caps[w];need(w not in waves and t['expected_positions']==64 and t['physical_ticks']==320 and t['scored']+t['eventless']==64 and z['source_native_writes']==32 and q['chunks']==z['chunks']and q['ticks']==list(range(t['start_tick']+1,t['end_tick']+1)),'complete actual chronological ordinary teacher wave/physical cap')
                waves[w]=dict(actual_ticks=t['physical_ticks'],scored=t['scored'],eventless=t['eventless'],actual_source_writers=z['source_native_writes'],start=t['start_tick'],end=t['end_tick'])
            elif st=='v17_actual_free':
                tag=z['tag'];k=z['source_instance_sha'];need(k not in panels[tag],'one exact free read per fixed panel/source')
                p=z['actual'];ids=[];first=None;eventful=True
                for a in z['ranks']:
                    if not a['eventful']:eventful=False;continue
                    b=base64.b64decode(a['score_f32_b64'],validate=True);s=np.frombuffer(b,dtype='<f4');need(s.size==50257 and np.isfinite(s).all()and sha(b)==a['score_f32_sha256'] and int(s.argmax())==a['winner'],'actual independent full-vocab native score and argmax');ids.append(a['winner']);score_arrays+=1
                    if a['position']==0:
                        target=z['expected'][0];v=s[target];o=s.copy();o[target]=-np.inf;first=dict(winner=a['winner'],rank=int((s>v).sum())+1,margin=float(v-o.max()))
                if eventful:need(ids==p['decision_ids'],'actual native free decisions from score arrays')
                exact=eventful and ids==z['expected']and p['learned_eos']and p['eventless_decisions']==0
                need(not z['exact']or exact,'actual exact never unavailable or incorrect')
                q=[e for e in z['source_receipts']if e['stage']=='v17_source_selected'];need(len(q)==1 and not q[0]['foreign_fallback']and not z['teacher_forced']and not z['target_output_authority'],'actual literal source scope no teacher/foreign output authority')
                if tag in ('A96','A192'):
                    a=witness(z);b=prior[(tag,k)];history_checks[(tag,k)]=[f for f in a if a[f]!=b[f]]
                panels[tag][k]=dict(source=k,category=z['category'],expected=z['expected'],first=first,decisions=p['decision_ids'],eventful_first=first is not None,exact=z['exact'],natural_eos=p['learned_eos'],row=q[0]['selected_row'],owner=z['owner']['raw_owner'],W=z['owner']['W'],tick=z['owner']['tick'],physical_ticks=p['physical_ticks'])
            elif st=='v17f_exact_historical_A_checkpoint':history_emitted[z['tag']]=z
            elif st=='v17f_A_anchor':anchor=z
            elif st=='v17f_actual_terminal_AB':result=z
            elif st=='v17f_current_owner_restore_mismatch':diffs.append(z)
            elif st=='terminal':terminal=z
    need(start and terminal and not terminal.get('active_phase',False) and not terminal.get('active_factorial',False) and not terminal.get('release_permitted',False),'actual terminal no active candidate')
    for t,p in panels.items():need(len({(v['owner'],v['W'],v['tick'])for v in p.values()})==1,'one frozen actual owner per free panel')
    for t,z in history_emitted.items():
        d=[history_checks[(t,k)]for k in panels[t]];need(len(d)==24 and z['all_exact']==all(not x for x in d),'independent historical full physical/score/W parity')
    if result:
        need(anchor and set(waves)==set(range(1,10)) and all(writers[w]==32 for w in waves)and len(panels['A192'])==len(panels['A-after-B96'])==24 and len(panels['B-before'])==len(panels['B96'])==48 and set(panels['A192'])==set(panels['A-after-B96']) and set(panels['B-before'])==set(panels['B96']),'complete actual native A192/B96 full source panels')
        need(next(iter(panels['B-before'].values()))['owner']==anchor['owner']['raw_owner'] and next(iter(panels['A192'].values()))['owner']==anchor['owner']['raw_owner'],'same real A-acquired owner prior B')
        need(next(iter(panels['A-after-B96'].values()))['owner']==next(iter(panels['B96'].values()))['owner']==result['owner']['raw_owner'],'same actual terminal B96 owner')
        def joined(a,b,k):
            x,y=a[k],b[k];target=x['expected'][0]
            return dict(source=k,category=x['category'],exact_pre=x['exact'],exact_post=y['exact'],retained=x['exact']and y['exact'],strict_new=x['eventful_first']and x['first']['winner']!=target and not x['exact']and y['exact'],pre_eventful=x['eventful_first'],post_eventful=y['eventful_first'],post_eos=y['natural_eos'],pre_first=x['first'],post_first=y['first'],pre_decisions=x['decisions'],post_decisions=y['decisions'])
        ar=[joined(panels['A192'],panels['A-after-B96'],k)for k in panels['A192']];br=[joined(panels['B-before'],panels['B96'],k)for k in panels['B-before']]
        def total(rr):return dict(n=len(rr),pre_exact=sum(z['exact_pre']for z in rr),post_exact=sum(z['exact_post']for z in rr),retained=sum(z['retained']for z in rr),strict_new=sum(z['strict_new']for z in rr),post_eventful=sum(z['post_eventful']for z in rr),post_eos=sum(z['post_eos']for z in rr))
        strata={g:total([r for r in ar+br if r['category']==g])for g in ('A_train','A_grammar','B_train','B_pair','B_grammar','B_both')}
        stats=dict(A=total(ar),B=total(br),Bheld=total([r for r in br if r['category']!='B_train']),strata=strata,rows=ar+br)
        need(stats['A']['retained']==result['old_A_retention_exact']and stats['B']['strict_new']==result['B']['strict_new']and stats['B']['post_exact']==result['B']['post_exact'],'independently recomputed actual full old retention/new exact counts')
    else:stats=None
    summary={tag:dict(n=len(p),exact=sum(z['exact']for z in p.values()),eventful_first=sum(z['eventful_first']for z in p.values()),natural_eos=sum(z['natural_eos']for z in p.values()),physical_ticks=sum(z['physical_ticks']for z in p.values()))for tag,p in panels.items()}
    return dict(raw_sha=rawsha.hexdigest(),raw_bytes=rawbytes,gzip_sha=sha(path.read_bytes()),stages=dict(counts),actual_full_score_arrays=score_arrays,waves=waves,panels=summary,historical_A={tag:dict(exact=sum(not v for (t,k),v in history_checks.items()if t==tag),n=sum(t==tag for t,k in history_checks))for tag in ('A96','A192')},actual_AB=stats,current_raw_restore_differences=diffs,terminal=terminal,scope='Exposed seed ordinary stock writer result only; independent full score and physical source join; no candidate phase or independently restored full snapshot replay.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--history',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=audit(a.raw,history(a.history));a.out.write_text(json.dumps(z,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v if k!='actual_AB'or v is None else {a:b for a,b in v.items()if a!='rows'} for k,v in z.items()},sort_keys=True))
